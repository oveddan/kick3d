// The little of Node the tests use. The project has no package with Node's own types.
declare module 'node:test' {
  export default function test(name: string, run: () => void): void;
}

declare module 'node:assert/strict' {
  const assert: {
    equal(actual: unknown, expected: unknown, message?: string): void;
    deepEqual(actual: unknown, expected: unknown, message?: string): void;
  };
  export default assert;
}

declare module 'node:module' {
  interface Resolved { readonly url: string }
  interface ResolveContext { readonly parentURL?: string }
  type Resolve = (name: string, context: ResolveContext) => Resolved;
  export function registerHooks(hooks: {
    resolve(name: string, context: ResolveContext, resolveNext: Resolve): Resolved;
  }): void;
}
