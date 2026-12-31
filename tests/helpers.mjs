import { test as base, expect } from '@playwright/test';

/** External services are only checked for being requested, never contacted. */
export const test = base.extend({
  page: async ({ page }, use) => {
    await page.route(/^https?:\/\/(?!localhost)/, (route) => route.abort());
    const errors = [];
    page.on('pageerror', (error) => errors.push(error.message));
    await use(page);
    expect(errors, 'uncaught page errors').toEqual([]);
  },
});
export { expect };

/** Every page path listed in the sitemap. */
export async function sitemapPaths(request) {
  const xml = await (await request.get('/sitemap.xml')).text();
  return [...xml.matchAll(/<loc>([^<]+)<\/loc>/g)].map((m) => new URL(m[1]).pathname);
}

export const EN_POSTS = ['neovim-experience', 'nlp-brief', 'over-refactoring-effects', 'vscode-plugins'];
export const FA_POSTS = ['bypass-sanctions', 'etc-principle', 'tracer-bullets'];
export const POST_PATHS = [...EN_POSTS.map((s) => `/posts/${s}/`), ...FA_POSTS.map((s) => `/fa/posts/${s}/`)];
