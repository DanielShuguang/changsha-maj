import { useCallback, useEffect, useState } from 'react';
import { shouldUseVirtualLandscape } from '../shared/mobileViewport';

interface ScreenOrientationWithLock extends ScreenOrientation {
  lock?: (orientation: 'landscape' | 'landscape-primary' | 'portrait') => Promise<void>;
}

interface DocumentElementWithWebkit extends HTMLElement {
  webkitRequestFullscreen?: () => Promise<void> | void;
}

interface DocumentWithWebkit extends Document {
  webkitFullscreenElement?: Element | null;
  webkitExitFullscreen?: () => Promise<void> | void;
}

function detectTouchMobile(): boolean {
  if (typeof window === 'undefined') return false;
  const coarse = window.matchMedia?.('(pointer: coarse)')?.matches ?? false;
  const uaMobile = /android|iphone|ipad|ipod|mobile/i.test(navigator.userAgent);
  return coarse || uaMobile;
}

function detectStandalone(): boolean {
  if (typeof window === 'undefined') return false;
  return (
    window.matchMedia?.('(display-mode: standalone)')?.matches ||
    window.matchMedia?.('(display-mode: fullscreen)')?.matches ||
    (window.navigator as unknown as { standalone?: boolean }).standalone === true
  );
}

function readIsFullscreen(): boolean {
  if (typeof document === 'undefined') return false;
  const doc = document as DocumentWithWebkit;
  return Boolean(doc.fullscreenElement || doc.webkitFullscreenElement);
}

/**
 * 移动端自动横屏与去地址栏协同 Hook：
 * 1. Android / 支持 Fullscreen API 的浏览器：进入牌局手势时自动请求全屏隐藏地址栏并尝试锁定原生横屏。
 * 2. iOS Safari / 微信内置浏览器等不支持原生锁屏方向的竖屏手机：自动启用 90° 无缝横屏舞台，
 *    并在手机物理横握后无缝切回原生横屏。
 */
export function useMobileFullscreenLandscape() {
  const [viewport, setViewport] = useState(() => ({
    width: typeof window !== 'undefined' ? window.innerWidth : 1280,
    height: typeof window !== 'undefined' ? window.innerHeight : 720,
    isTouchMobile: detectTouchMobile(),
  }));
  const [isFullscreen, setIsFullscreen] = useState(readIsFullscreen);
  const [isStandalone, setIsStandalone] = useState(detectStandalone);
  const [userDisabledVirtualLandscape, setUserDisabledVirtualLandscape] = useState(false);

  useEffect(() => {
    const syncViewport = () => {
      const vv = window.visualViewport;
      setViewport({
        width: Math.round(vv?.width ?? window.innerWidth),
        height: Math.round(vv?.height ?? window.innerHeight),
        isTouchMobile: detectTouchMobile(),
      });
    };
    const syncFullscreen = () => {
      setIsFullscreen(readIsFullscreen());
      setIsStandalone(detectStandalone());
    };

    syncViewport();
    syncFullscreen();

    window.addEventListener('resize', syncViewport);
    window.addEventListener('orientationchange', syncViewport);
    window.visualViewport?.addEventListener('resize', syncViewport);
    document.addEventListener('fullscreenchange', syncFullscreen);
    document.addEventListener('webkitfullscreenchange', syncFullscreen as EventListener);

    return () => {
      window.removeEventListener('resize', syncViewport);
      window.removeEventListener('orientationchange', syncViewport);
      window.visualViewport?.removeEventListener('resize', syncViewport);
      document.removeEventListener('fullscreenchange', syncFullscreen);
      document.removeEventListener('webkitfullscreenchange', syncFullscreen as EventListener);
    };
  }, []);

  const virtualLandscape = shouldUseVirtualLandscape({
    isTouchMobile: viewport.isTouchMobile,
    viewportWidth: viewport.width,
    viewportHeight: viewport.height,
    userDisabled: userDisabledVirtualLandscape,
  });

  const enterImmersiveLandscape = useCallback(async () => {
    if (typeof document === 'undefined' || typeof window === 'undefined') return;
    // 1. 请求全屏以彻底隐藏移动端地址栏与底部工具栏
    const docEl = document.documentElement as DocumentElementWithWebkit;
    if (!readIsFullscreen()) {
      try {
        if (typeof docEl.requestFullscreen === 'function') {
          await docEl.requestFullscreen({ navigationUI: 'hide' });
        } else if (typeof docEl.webkitRequestFullscreen === 'function') {
          await docEl.webkitRequestFullscreen();
        }
      } catch {
        // iOS Safari 等环境不支持 Fullscreen API 时静默降级
      }
    }
    // 2. 尝试原生锁定横屏（Android Chrome/Edge 全屏下直接生效）
    try {
      const orient = window.screen?.orientation as ScreenOrientationWithLock | undefined;
      if (orient && typeof orient.lock === 'function') {
        await orient.lock('landscape');
      }
    } catch {
      // 不支持方向锁定时由竖屏智能横屏舞台接管
    }
    // 3. 轻推滚动以促使部分移动端浏览器收起地址栏
    try {
      window.scrollTo(0, 1);
    } catch {
      // ignore
    }
  }, []);

  const exitImmersiveFullscreen = useCallback(async () => {
    if (typeof document === 'undefined') return;
    const doc = document as DocumentWithWebkit;
    try {
      const orient = window.screen?.orientation as ScreenOrientationWithLock | undefined;
      orient?.unlock?.();
    } catch {
      // ignore
    }
    try {
      if (doc.fullscreenElement && typeof doc.exitFullscreen === 'function') {
        await doc.exitFullscreen();
      } else if (doc.webkitFullscreenElement && typeof doc.webkitExitFullscreen === 'function') {
        await doc.webkitExitFullscreen();
      }
    } catch {
      // ignore
    }
  }, []);

  const toggleFullscreen = useCallback(() => {
    if (readIsFullscreen()) {
      void exitImmersiveFullscreen();
    } else {
      void enterImmersiveLandscape();
    }
  }, [enterImmersiveLandscape, exitImmersiveFullscreen]);

  const toggleVirtualLandscape = useCallback(() => {
    setUserDisabledVirtualLandscape((prev) => !prev);
  }, []);

  return {
    viewportWidth: viewport.width,
    viewportHeight: viewport.height,
    isTouchMobile: viewport.isTouchMobile,
    isFullscreen,
    isStandalone,
    virtualLandscape,
    userDisabledVirtualLandscape,
    enterImmersiveLandscape,
    exitImmersiveFullscreen,
    toggleFullscreen,
    toggleVirtualLandscape,
  };
}
