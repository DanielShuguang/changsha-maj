import React, { useEffect, useState } from 'react';
import { Download, Smartphone, X } from './icons';

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed'; platform: string }>;
}

/**
 * 轻量桌面安装入口：
 * - 已处于全屏/独立 PWA 模式时自动隐藏，不打扰界面
 * - Android/Chromium 支持原生一键安装去地址栏
 * - iOS Safari 提供极简两步「分享 → 添加到主屏幕」说明，安装后永久去掉地址栏
 */
export const PWAInstallButton: React.FC<{ compact?: boolean }> = ({ compact = false }) => {
  const [deferredPrompt, setDeferredPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [isInstalled, setIsInstalled] = useState(false);
  const [isIOS, setIsIOS] = useState(false);
  const [showIOSGuide, setShowIOSGuide] = useState(false);

  useEffect(() => {
    const standalone =
      window.matchMedia?.('(display-mode: standalone)')?.matches ||
      window.matchMedia?.('(display-mode: fullscreen)')?.matches ||
      (window.navigator as unknown as { standalone?: boolean }).standalone === true;
    setIsInstalled(standalone);

    const ua = window.navigator.userAgent.toLowerCase();
    setIsIOS(/iphone|ipad|ipod/.test(ua));

    const onBeforeInstall = (e: Event) => {
      e.preventDefault();
      setDeferredPrompt(e as BeforeInstallPromptEvent);
    };
    const onInstalled = () => {
      setIsInstalled(true);
      setDeferredPrompt(null);
    };

    window.addEventListener('beforeinstallprompt', onBeforeInstall);
    window.addEventListener('appinstalled', onInstalled);
    return () => {
      window.removeEventListener('beforeinstallprompt', onBeforeInstall);
      window.removeEventListener('appinstalled', onInstalled);
    };
  }, []);

  if (isInstalled) return null;

  if (deferredPrompt) {
    return (
      <button
        type="button"
        onClick={async () => {
          await deferredPrompt.prompt();
          const { outcome } = await deferredPrompt.userChoice;
          if (outcome === 'accepted') {
            setIsInstalled(true);
            setDeferredPrompt(null);
          }
        }}
        title="安装到桌面，全屏无地址栏畅玩"
        aria-label="安装到桌面全屏畅玩"
        className="th-pill inline-flex min-h-[36px] items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-[#f3dfb6] hover:border-[#dfc070] whitespace-nowrap"
      >
        <Download className="h-3.5 w-3.5 text-[#dfc070]" />
        {!compact && <span>全屏安装</span>}
      </button>
    );
  }

  if (isIOS) {
    return (
      <>
        <button
          type="button"
          onClick={() => setShowIOSGuide(true)}
          title="添加到主屏幕，打开即全屏无地址栏"
          aria-label="全屏安装说明"
          className="th-pill inline-flex min-h-[36px] items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-[#f3dfb6] hover:border-[#dfc070] whitespace-nowrap"
        >
          <Smartphone className="h-3.5 w-3.5 text-[#dfc070]" />
          {!compact && <span>去地址栏</span>}
        </button>

        {showIOSGuide && (
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/72 p-4"
            onClick={() => setShowIOSGuide(false)}
          >
            <div
              className="th-panel th-animate-modal w-full max-w-xs rounded-xl p-4 text-left"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="mb-2.5 flex items-center justify-between border-b border-[#4a3221] pb-2">
                <h3 className="font-display text-sm font-bold text-[#f9ebd4]">
                  全屏无地址栏畅玩
                </h3>
                <button
                  type="button"
                  onClick={() => setShowIOSGuide(false)}
                  aria-label="关闭说明"
                  className="rounded p-1 text-[#bfa786] hover:text-white"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <p className="text-xs leading-relaxed text-[#d9c5a5]">
                1. 点击 Safari 底部工具栏的 <strong className="text-[#ffe39a]">分享</strong> 按钮。
                <br />
                2. 选择 <strong className="text-[#ffe39a]">添加到主屏幕</strong>，从桌面图标打开即可永久全屏隐藏地址栏。
              </p>
              <button
                type="button"
                onClick={() => setShowIOSGuide(false)}
                className="th-btn-primary mt-3.5 w-full rounded-lg py-2 text-xs font-bold"
              >
                知道了
              </button>
            </div>
          </div>
        )}
      </>
    );
  }

  return null;
};
