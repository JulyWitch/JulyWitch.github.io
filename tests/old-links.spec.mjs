import { readFileSync } from 'node:fs';
import { test, expect, POST_PATHS } from './helpers.mjs';

// Every page and feed of the previous site, taken from a build of it.
const oldUrls = readFileSync(new URL('./old-urls.txt', import.meta.url), 'utf8').split('\n').filter(Boolean);
const persianTag = /^\/tags\/[^/]+\/(page\/1\/)?$/;

/** Where each old page address should end up. */
function destination(old) {
  const special = {
    '/page/1/': '/', '/en/page/1/': '/', '/posts/page/1/': '/posts/', '/en/posts/page/1/': '/posts/',
    '/categories/': '/fa/posts/', '/series/': '/fa/posts/', '/en/categories/': '/posts/', '/en/series/': '/posts/',
  };
  if (special[old]) return special[old];
  const path = old.replace(/page\/1\/$/, '');
  if (path.startsWith('/en/')) return path.slice(3);
  if (path === '/fa/') return path;
  if (/^\/posts\/.+/.test(path) || persianTag.test(old)) return `/fa${path}`;
  return path; // /, /posts/, /tags/, /search/, /about/ are pages of the new site.
}

test('every old page address reaches its new page', async ({ page }) => {
  const pages = oldUrls.filter((u) => u.endsWith('/'));
  expect(pages.length).toBeGreaterThan(60);
  for (const old of pages) {
    await page.goto(encodeURI(old));
    const wanted = destination(old);
    await page.waitForURL((url) => decodeURIComponent(url.pathname) === wanted, { timeout: 5000 }).catch(() => {});
    expect(decodeURIComponent(new URL(page.url()).pathname), old).toBe(wanted);
    await expect(page.locator('h1'), old).toBeVisible();
    await expect(page.locator('h1'), old).not.toHaveText('This page does not exist.');
  }
});

test('old feed and sitemap addresses still answer with XML', async ({ request }) => {
  const feeds = oldUrls.filter((u) => u.endsWith('.xml'));
  expect(feeds.length).toBeGreaterThan(20);
  for (const old of feeds) {
    const response = await request.get(encodeURI(old));
    expect(response.status(), old).toBe(200);
    expect(await response.text(), old).toMatch(/<(rss|urlset|sitemapindex)\b/);
  }
  // A Persian subscriber of the old root feed still gets Persian Posts.
  expect(await (await request.get('/index.xml')).text()).toContain('/fa/posts/tracer-bullets/');
  expect(await (await request.get('/en/index.xml')).text()).toContain('/posts/nlp-brief/');
});

test('Giscus loads on each Post and matches it by its old pathname', async ({ page }) => {
  for (const path of POST_PATHS) {
    const client = page.waitForRequest('https://giscus.app/client.js');
    await page.goto(path);
    await client;
    const script = page.locator('script[src="https://giscus.app/client.js"]');
    const slug = path.split('/').at(-2);
    const oldTerm = path.startsWith('/fa/') ? `posts/${slug}/` : `en/posts/${slug}/`;
    await expect(script).toHaveAttribute('data-mapping', 'specific');
    await expect(script).toHaveAttribute('data-term', oldTerm);
    await expect(script).toHaveAttribute('data-repo', 'julywitch/discussions');
    await expect(script).toHaveAttribute('data-lang', path.startsWith('/fa/') ? 'fa' : 'en');
  }
});
