// Lets Node run the page's TypeScript as it is written, without a browser and without a build. The modules
// import one another by the names of the built files (./clips.js); here such a name is answered with the
// source beside it (./clips.ts). What has no source, as geometry.js, is where the build puts it.
import { registerHooks } from 'node:module';

const SOURCES = '/app/explorer/src/';
const BUILT = '/app/explorer/';

registerHooks({
  resolve(name, context, resolveNext) {
    const isOwnModule = name.startsWith('.') && name.endsWith('.js');
    if (!isOwnModule) return resolveNext(name, context);
    try {
      return resolveNext(name.replace(/\.js$/, '.ts'), context);
    } catch {
      const address = new URL(name, context.parentURL).href;
      return resolveNext(address.replace(SOURCES, BUILT), context);
    }
  },
});

// The page reads its settings from its address as it loads: here it is one that asks for nothing.
Object.assign(globalThis, { location: { search: '' } });
// Nor does it have a style sheet: a colour that is asked of it is empty.
Object.assign(globalThis, {
  document: { documentElement: {} }, getComputedStyle: () => ({ getPropertyValue: () => '' }),
});
