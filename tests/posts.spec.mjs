import { execSync } from 'node:child_process';
import { readFileSync, rmSync, writeFileSync } from 'node:fs';
import { test, expect, EN_POSTS, FA_POSTS, POST_PATHS } from './helpers.mjs';

test('all seven Posts render with their images', async ({ page }) => {
  expect(POST_PATHS).toHaveLength(7);
  for (const path of POST_PATHS) {
    const response = await page.goto(path);
    expect(response.status(), path).toBe(200);
    await expect(page.locator('article h1')).not.toBeEmpty();
    expect((await page.locator('.prose').innerText()).length, path).toBeGreaterThan(500);
    for (const image of await page.locator('article img').all()) {
      await image.scrollIntoViewIfNeeded();
      await expect.poll(() => image.evaluate((el) => el.complete && el.naturalWidth > 0), { message: path }).toBe(true);
    }
    expect(await page.locator('.prose').innerText(), path).not.toContain('{{<');
  }
  await page.goto('/posts/vscode-plugins/');
  await expect(page.locator('.prose img')).toHaveCount(2);
});

test('blog lists by language, tags, and the latest three on home', async ({ page }) => {
  await page.goto('/posts/');
  await expect(page.locator('main li h2')).toHaveCount(EN_POSTS.length);
  await page.goto('/fa/posts/');
  await expect(page.locator('main li h2')).toHaveCount(FA_POSTS.length);

  await page.goto('/posts/neovim-experience/');
  await page.locator('article header a.tag', { hasText: 'nvim' }).click();
  await expect(page).toHaveURL('/tags/nvim/');
  await expect(page.locator('main li h2')).toHaveText([/Neovim/]);
  await page.getByRole('link', { name: 'All tags' }).click();
  await expect(page).toHaveURL('/tags/');
  expect(await page.locator('main a.tag').count()).toBeGreaterThan(5);

  await page.goto('/');
  const latest = page.locator('[data-section="posts"] h3');
  await expect(latest).toHaveText([/Over-Refactoring/, /Neovim/, /NLP|VS Code/]);
  await latest.first().click();
  await expect(page).toHaveURL('/posts/over-refactoring-effects/');
});

test('table of contents jumps to a section; code can be copied', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto('/fa/posts/bypass-sanctions/');
  const entry = page.locator('[data-toc] nav a').nth(1);
  const target = await entry.getAttribute('href');
  await entry.click();
  await expect(page.locator(`[id="${decodeURIComponent(target.slice(1))}"]`)).toBeInViewport();

  const block = page.locator('.code-wrap').first();
  const code = await block.locator('code').textContent();
  await block.getByRole('button', { name: 'کپی' }).click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(code.replace(/\n$/, ''));
  await expect(block.locator('pre')).toHaveCSS('direction', 'ltr');
});

test('one RSS feed per language', async ({ request }) => {
  for (const [url, slugs, prefix] of [['/rss.xml', EN_POSTS, '/posts/'], ['/fa/rss.xml', FA_POSTS, '/fa/posts/']]) {
    const response = await request.get(url);
    expect(response.status()).toBe(200);
    const links = [...(await response.text()).matchAll(/<item>.*?<link>([^<]+)<\/link>/gs)].map((m) => new URL(m[1]).pathname);
    expect(links.sort()).toEqual(slugs.map((s) => `${prefix}${s}/`).sort());
  }
});

test('adding a Markdown file adds a Post', async () => {
  test.setTimeout(120_000);
  const file = 'content/posts/zz-temporary-test.en.md';
  writeFileSync(file, '---\ntitle: Temporary test post\ndate: 2000-01-01\ntags: [temp]\n---\n\nHello.\n');
  try {
    execSync('npx astro build --outDir dist-added', { stdio: 'pipe' });
    expect(readFileSync('dist-added/posts/zz-temporary-test/index.html', 'utf8')).toContain('Temporary test post');
    expect(readFileSync('dist-added/posts/index.html', 'utf8')).toContain('Temporary test post');
    expect(readFileSync('dist-added/rss.xml', 'utf8')).toContain('/posts/zz-temporary-test/');
  } finally {
    rmSync(file);
    rmSync('dist-added', { recursive: true, force: true });
  }
});
