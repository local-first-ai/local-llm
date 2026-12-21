// SPDX-License-Identifier: Apache-2.0

// A small moving excerpt from the local model. Keep the rendered tail
// independent from the full transcript and avoid starting on a low surrogate.
export function activityPreview(text: string): string {
  const tail = text.slice(-180).replace(/\s+/g, ' ').trim();
  if (tail.length <= 60) return tail;
  let start = tail.length - 60;
  const code = tail.charCodeAt(start);
  if (code >= 0xDC00 && code <= 0xDFFF) start++;
  return '…' + tail.slice(start);
}
