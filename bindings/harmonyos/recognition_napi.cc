// SPDX-License-Identifier: Apache-2.0
#include "napi/native_api.h"
#include "recognition.h"

#include <mutex>
#include <stdexcept>

namespace {
std::mutex inference;

void Check(napi_status status) {
  if (status != napi_ok) throw std::invalid_argument("Invalid recognition input");
}

template<bool Page>
napi_value Recognize(napi_env env, napi_callback_info info) {
  try {
    constexpr size_t count = Page ? 5 : 4;
    napi_value args[count]{};
    size_t argc = count;
    Check(napi_get_cb_info(env, info, &argc, args, nullptr, nullptr));
    if (argc != count) throw std::invalid_argument("Wrong argument count");
    char dir[1024];
    size_t size = 0;
    Check(napi_get_value_string_utf8(env, args[0], dir, sizeof(dir), &size));
    if (!size || size >= sizeof(dir) - 1) throw std::invalid_argument("Invalid model directory");
    void *data = nullptr;
    Check(napi_get_arraybuffer_info(env, args[1], &data, &size));
    bool npu = false;
    Check(napi_get_value_bool(env, args[count - 1], &npu));
    std::string text;
    std::lock_guard<std::mutex> guard(inference);
    if constexpr (Page) {
      int32_t w, h;
      Check(napi_get_value_int32(env, args[2], &w));
      Check(napi_get_value_int32(env, args[3], &h));
      if (w < 1 || h < 1 || w > 2048 || h > 2048 || size != size_t(w) * h * 4)
        throw std::invalid_argument("Expected packed RGBA");
      text = local_llm::recognition::ReadPage(dir, static_cast<uint8_t *>(data), w, h, npu);
    } else {
      bool chinese = false;
      Check(napi_get_value_bool(env, args[2], &chinese));
      if (size % 2) throw std::invalid_argument("Expected PCM16");
      text = local_llm::recognition::Transcribe(dir, static_cast<int16_t *>(data), size / 2, chinese, npu);
    }
    napi_value output;
    Check(napi_create_string_utf8(env, text.data(), text.size(), &output));
    return output;
  } catch (const std::exception &e) {
    napi_throw_error(env, nullptr, e.what());
  } catch (...) {
    napi_throw_error(env, nullptr, "Recognition failed");
  }
  return nullptr;
}

napi_value Init(napi_env env, napi_value exports) {
  napi_property_descriptor methods[] = {
    {"speech", nullptr, Recognize<false>, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"page", nullptr, Recognize<true>, nullptr, nullptr, nullptr, napi_default, nullptr}
  };
  napi_define_properties(env, exports, 2, methods);
  return exports;
}
napi_module module = {1, 0, nullptr, Init, "recognition_napi", nullptr, {0}};
}  // namespace

extern "C" __attribute__((constructor)) void RegisterRecognition() {
  napi_module_register(&module);
}
