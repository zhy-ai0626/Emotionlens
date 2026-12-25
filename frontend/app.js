/* Compatibility stub. The app now lives in main.js (an ES module).
   A browser that still has the old index.html cached loads this file
   instead; reloading revalidates index.html (served with no-cache) and
   picks up the new page. The sessionStorage flag prevents a reload loop. */
(function () {
  if (!sessionStorage.getItem('emotionlens-reloaded')) {
    sessionStorage.setItem('emotionlens-reloaded', '1');
    location.reload();
  } else {
    console.warn('EmotionLens: stale page — press Shift+Reload to refresh.');
  }
})();
