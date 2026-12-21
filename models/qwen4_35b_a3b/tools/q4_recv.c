// Fast resumable raw-TCP file receiver for HarmonyOS BinRunner over `hdc rport`!
// Connects to 127.0.0.1:<port>, sends current file size (u64), then receives framed 4MiB blocks:
//   [u64 offset][u32 len][u32 crc32][payload...], writes via pwrite, replies [u32 magic 0x4F4B3031].
// The host verifies the partial file before resuming and the full digest before renaming.
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

static uint32_t crc32_tbl[256];
static void init_crc32(void) {
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
    crc32_tbl[i] = c;
  }
}
static uint32_t calc_crc32(const uint8_t *p, size_t n) {
  uint32_t c = 0xFFFFFFFFU;
  for (size_t i = 0; i < n; ++i) c = crc32_tbl[(c ^ p[i]) & 0xFFU] ^ (c >> 8);
  return c ^ 0xFFFFFFFFU;
}

static int read_exact(int fd, void *buf, size_t n) {
  uint8_t *p = (uint8_t *)buf;
  size_t got = 0;
  while (got < n) {
    ssize_t r = recv(fd, p + got, n - got, 0);
    if (r <= 0) return -1;
    got += (size_t)r;
  }
  return 0;
}

static int write_exact_sock(int fd, const void *buf, size_t n) {
  const uint8_t *p = (const uint8_t *)buf;
  size_t sent = 0;
  while (sent < n) {
    ssize_t w = send(fd, p + sent, n - sent, 0);
    if (w <= 0) return -1;
    sent += (size_t)w;
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 4) { fprintf(stderr, "usage: q4-recv <port> <dest_path> <total_bytes>\n"); return 2; }
  init_crc32();
  int port = atoi(argv[1]);
  const char *path = argv[2];
  uint64_t total_bytes = strtoull(argv[3], NULL, 10);

  int ffd = open(path, O_RDWR | O_CREAT, 0664);
  if (ffd < 0) { perror("open"); return 1; }
  struct stat st;
  if (fstat(ffd, &st) != 0) { perror("fstat"); close(ffd); return 1; }
  uint64_t cur_off = (uint64_t)st.st_size;
  if (cur_off > total_bytes) { close(ffd); return 1; }

  int s = socket(AF_INET, SOCK_STREAM, 0);
  if (s < 0) { perror("socket"); return 1; }
  int one = 1, rcv = 4 * 1024 * 1024;
  setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  setsockopt(s, SOL_SOCKET, SO_RCVBUF, &rcv, sizeof(rcv));
  struct sockaddr_in addr;
  memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) { perror("connect"); close(s); close(ffd); return 1; }

  // Tell host our current committed byte offset
  if (write_exact_sock(s, &cur_off, 8) != 0) { close(s); close(ffd); return 1; }

  const size_t kMaxBlk = 4 * 1024 * 1024;
  uint8_t *buf = (uint8_t *)malloc(kMaxBlk);
  if (!buf) { close(s); close(ffd); return 1; }
  uint64_t written = cur_off;
  while (1) {
    uint64_t off = 0;
    uint32_t hdr[2] = {0, 0};  // len, crc32
    if (read_exact(s, &off, 8) != 0 || read_exact(s, hdr, 8) != 0) {
      fprintf(stderr, "EOF/disconnect at %llu\n", (unsigned long long)written);
      break;
    }
    uint32_t len = hdr[0], exp_crc = hdr[1];
    if (off != written || len > total_bytes - written) break;
    if (len == 0) {
      if (written != total_bytes || fsync(ffd) != 0) break;
      uint32_t ack = 0x444F4E45U;
      write_exact_sock(s, &ack, 4);
      printf("Q4_RECV_DONE %llu\n", (unsigned long long)written);
      free(buf); close(s); close(ffd);
      return 0;
    }
    if (len > kMaxBlk || read_exact(s, buf, len) != 0) {
      fprintf(stderr, "read payload failed at %llu\n", (unsigned long long)off);
      break;
    }
    uint32_t got_crc = calc_crc32(buf, len);
    if (got_crc != exp_crc) {
      fprintf(stderr, "CRC mismatch at %llu: got=%08x exp=%08x\n", (unsigned long long)off, got_crc, exp_crc);
      break;
    }
    size_t done = 0;
    while (done < len) {
      ssize_t w = pwrite(ffd, buf + done, len - done, (off_t)(off + done));
      if (w <= 0) { perror("pwrite"); free(buf); close(s); close(ffd); return 1; }
      done += (size_t)w;
    }
    if (off + len > written) written = off + len;
    uint32_t ack = 0x4F4B3031U;
    if (write_exact_sock(s, &ack, 4) != 0) break;
  }
  fsync(ffd);
  free(buf); close(s); close(ffd);
  return 1;
}
