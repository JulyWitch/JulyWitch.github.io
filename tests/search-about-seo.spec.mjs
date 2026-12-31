import { test, expect, sitemapPaths } from './helpers.mjs';

for (const [path, query, url] of [
  ['/search/', 'neovim', '/posts/neovim-experience/'],
  ['/search/', 'WakaTime', '/posts/vscode-plugins/'],
  ['/fa/search/', 'تحریم', '/fa/posts/bypass-sanctions/'],
  ['/fa/search/', 'پروژه', '/fa/posts/tracer-bullets/'],
]) {
  test(`search finds "${query}"`, async ({ page }) => {
    await page.goto(path);
    await page.getByRole('searchbox').fill(query);
    await expect(page.locator(`[data-results-list] a[href="${url}"]`)).toBeVisible();
    await page.getByRole('searchbox').fill('qqzzxxvv');
    await expect(page.locator('[data-results-list] li')).toHaveCount(0);
    await expect(page.getByRole('status')).not.toBeEmpty();
  });
}

test('About exists in both languages and is linked in the footer', async ({ page }) => {
  await page.goto('/');
  await page.locator('footer').getByRole('link', { name: 'About' }).click();
  await expect(page).toHaveURL('/about/');
  const english = await page.locator('.prose').innerText();
  expect(english).toContain('personal blog');
  expect(english).not.toMatch(/\b(19|20)\d\d\b|\byears?\b/i);
  await page.goto('/fa/');
  await page.locator('footer').getByRole('link', { name: 'درباره من' }).click();
  await expect(page).toHaveURL('/fa/about/');
  await expect(page.locator('.prose')).toContainText('من سجادم');
});

test('every page has title, description, canonical, social preview and alternates', async ({ page, request }) => {
  const paths = await sitemapPaths(request);
  expect(paths.length).toBeGreaterThan(15);
  const images = new Set();
  for (const path of paths) {
    const response = await page.goto(path);
    expect(response.status(), path).toBe(200);
    expect((await page.title()).length, path).toBeGreaterThan(5);
    const meta = (selector, attr = 'content') => page.locator(selector).getAttribute(attr);
    expect((await meta('meta[name="description"]')).length, path).toBeGreaterThan(20);
    expect(new URL(await meta('link[rel="canonical"]', 'href')).pathname).toBe(path);
    expect(await meta('meta[property="og:title"]'), path).toBeTruthy();
    expect(await meta('meta[name="twitter:card"]'), path).toBe('summary_large_image');
    images.add(new URL(await meta('meta[property="og:image"]')).pathname);
    // Posts and tag pages exist in one language only.
    const single = /\/(posts|tags)\/.+/.test(path);
    const alternates = page.locator('link[hreflang]');
    await expect(alternates, path).toHaveCount(single ? 0 : 3);
    if (!single) {
      for (const link of await alternates.all()) expect(paths).toContain(new URL(await link.getAttribute('href')).pathname);
    }
  }
  for (const image of images) expect((await request.get(image)).status(), image).toBe(200);
});

test('robots file points to the sitemap', async ({ request }) => {
  expect(await (await request.get('/robots.txt')).text()).toContain('Sitemap: https://sajadabdollahi.ir/sitemap.xml');
});
