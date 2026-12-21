// SPDX-License-Identifier: Apache-2.0

export function useChinese(choice: string, systemLanguage: string): boolean {
  if (choice === 'en') return false;
  if (choice === 'zh') return true;
  return /^zh(?:[-_]|$)/i.test(systemLanguage);
}

export function languageLabel(choice: string, zh: boolean): string {
  if (choice === 'en') return 'English';
  if (choice === 'zh') return '简体中文';
  return zh ? '跟随系统' : 'Follow system';
}

export function bannerText(key: string, zh: boolean): string {
  switch (key) {
    case 'missing':
      return zh ? '请先安装离线模型文件。' : 'Install the offline model files to start chatting.';
    case 'load':
      return zh ? '暂时无法启动离线对话，请重试。' : 'Couldn’t start offline chat. Please try again.';
    case 'attachment':
      return zh ? '附件已更改，请重新提问。' : 'The attachment changed. Please ask again.';
    case 'busy':
      return zh ? '请稍后再试。' : 'Still getting ready. Please try again.';
    case 'shorten':
      return zh ? '内容过长，请缩短问题。' : 'Please shorten your question.';
    case 'reply':
      return zh ? '回答失败，请重试。' : 'Couldn’t finish the reply. Try again.';
    default:
      return '';
  }
}
