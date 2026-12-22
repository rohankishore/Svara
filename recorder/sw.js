const CACHE = "svara-v1";
const FILES = ["./", "index.html", "app.js", "config.js", "worklet.js", "prompts.json", "manifest.json", "icon.svg",
  "jszip.min.js"];
self.addEventListener("install", e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES))));
// network first so updates arrive; cache when offline
self.addEventListener("fetch", e => {
  if (e.request.method !== "GET") return;
  e.respondWith(fetch(e.request).catch(() => caches.match(e.request)));
});
