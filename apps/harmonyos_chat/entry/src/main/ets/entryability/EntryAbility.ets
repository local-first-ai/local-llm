import { AbilityConstant, UIAbility, Want } from '@kit.AbilityKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { i18n } from '@kit.LocalizationKit';
import { window } from '@kit.ArkUI';

const DOMAIN = 0x3200;
const TAG = 'Qwen4Ability';

export default class EntryAbility extends UIAbility {
  onConfigurationUpdate(): void {
    this.refreshSystemLanguage();
  }

  private refreshSystemLanguage(): void {
    AppStorage.setOrCreate<string>('systemLanguage', i18n.System.getSystemLanguage());
  }

  onCreate(want: Want, launchParam: AbilityConstant.LaunchParam): void {
    this.refreshSystemLanguage();
    AppStorage.setOrCreate<boolean>('chatBackground', false);
    AppStorage.setOrCreate<string>('appFilesDir', this.context.filesDir);
  }

  onDestroy(): void {
    hilog.info(DOMAIN, TAG, 'EntryAbility onDestroy');
  }

  onWindowStageCreate(windowStage: window.WindowStage): void {
    hilog.info(DOMAIN, TAG, 'EntryAbility onWindowStageCreate');
    try {
      const mainWin: window.Window = windowStage.getMainWindowSync();
      mainWin.setWindowSystemBarProperties({
        statusBarColor: '#FFFFFF',
        statusBarContentColor: '#192139',
        navigationBarColor: '#FFFFFF',
        navigationBarContentColor: '#192139'
      });
    } catch (err) {
      hilog.warn(DOMAIN, TAG, 'setWindowSystemBarProperties skipped');
    }

    windowStage.loadContent('pages/Index', (err) => {
      if (err.code) {
        hilog.error(DOMAIN, TAG, 'Failed to load pages/Index: %{public}s', JSON.stringify(err));
        return;
      }
      hilog.info(DOMAIN, TAG, 'Succeeded in loading pages/Index');
    });
  }

  onWindowStageDestroy(): void {
    hilog.info(DOMAIN, TAG, 'EntryAbility onWindowStageDestroy');
  }

  onForeground(): void {
    this.refreshSystemLanguage();
    AppStorage.setOrCreate<boolean>('chatBackground', false);
  }

  onBackground(): void {
    AppStorage.setOrCreate<boolean>('chatBackground', true);
  }
}
