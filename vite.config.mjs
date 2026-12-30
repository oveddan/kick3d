// Builds the React version of the live page into one file, app/explorer/show/live_react.js: the page server hands out
// the .js files of that folder. live.html?page=react loads it. With --mode story it builds the 3D build-up instead,
// app/explorer/show/live_story.js, for live.html?page=story.
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const inExplorer = (path) => fileURLToPath(new URL(`./app/explorer/${path}`, import.meta.url));
export default defineConfig(({ mode }) => {
 const page = mode === 'story' ? { source: 'src/story', file: 'live_story.js' } : { source: 'src/live_react', file: 'live_react.js' };
 return {
  root: inExplorer(page.source),
  plugins: [react()],
  // geometry.js is plain JavaScript beside the pages; its types stand in src/geometry.d.ts
  resolve: { alias: [{ find: /^(\.\.?\/)+geometry\.js$/, replacement: inExplorer('geometry.js') }] },
  publicDir: false,
  define: { 'process.env.NODE_ENV': '"production"' },
  build: {
    outDir: inExplorer('show'), emptyOutDir: false, target: 'es2024',
    lib: { entry: inExplorer(`${page.source}/main.tsx`), formats: ['es'], fileName: () => page.file },
  },
 };
});
