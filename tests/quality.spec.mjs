import { existsSync, readFileSync } from 'node:fs';
import { test, expect, sitemapPaths } from './helpers.mjs';

for (const width of [320, 390]) {
  test(`no page scrolls sideways at ${width}px`, async ({ page, request }) => {
    test.setTimeout(120_000);
    await page.setViewportSize({ width, height: 800 });
    const wide = [];
    for (const path of [...(await sitemapPaths(request)), '/404.html']) {
      await page.goto(path);
      const scroll = await page.evaluate(() => document.documentElement.scrollWidth);
      if (scroll > width) wide.push(`${path} (${scroll})`);
    }
    expect(wide).toEqual([]);
  });
}

test('keyboard: skip link first, visible focus, menu and theme reachable', async ({ page }) => {
  await page.goto('/');
  await page.keyboard.press('Tab');
  const skip = page.getByRole('link', { name: 'Skip to content' });
  await expect(skip).toBeFocused();
  await expect(skip).toBeInViewport();
  for (let i = 0; i < 12; i++) {
    await page.keyboard.press('Tab');
    const focus = await page.evaluate(() => {
      const el = document.activeElement;
      return { tag: el.outerHTML.slice(0, 80), outline: getComputedStyle(el).outlineStyle, width: el.getBoundingClientRect().width };
    });
    expect(focus.width, focus.tag).toBeGreaterThan(0);
    expect(focus.outline, focus.tag).toBe('solid');
  }

  await page.setViewportSize({ width: 390, height: 800 });
  await page.goto('/');
  const menu = page.locator('[data-menu] summary');
  await menu.focus();
  await page.keyboard.press('Enter');
  await expect(page.locator('[data-menu]').getByRole('link', { name: 'Blog' })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.locator('[data-menu]')).not.toHaveAttribute('open');
  await expect(menu).toBeFocused();
});

test('every image has an alt and every control has a name', async ({ page, request }) => {
  test.setTimeout(120_000);
  for (const path of await sitemapPaths(request)) {
    await page.goto(path);
    expect(await page.locator('img:not([alt])').count(), path).toBe(0);
    const unnamed = await page.$$eval('a[href], button, summary, input', (els) =>
      els
        .filter((el) => !el.closest('[aria-hidden="true"]'))
        .filter((el) => !(el.textContent.trim() || el.getAttribute('aria-label') || el.labels?.length || el.querySelector('img[alt]:not([alt=""])')))
        .map((el) => el.outerHTML.slice(0, 120)),
    );
    expect(unnamed, path).toEqual([]);
  }
});

test('no removed case study, placeholder project or listed employer appears', async ({ page, request }) => {
  test.setTimeout(120_000);
  // Employer names stay out of the repository: list them, one per line, in this untracked file.
  const list = new URL('./employer-denylist.local.txt', import.meta.url);
  const employers = existsSync(list) ? readFileSync(list, 'utf8').split('\n').map((s) => s.trim()).filter(Boolean) : [];
  if (!employers.length) test.info().annotations.push({ type: 'warning', description: 'No employer denylist: names not checked.' });
  const banned = ['[Placeholder]', 'Private Dart Package Repository', 'Radius Geo-Search', 'International Clients', ...employers];
  for (const path of await sitemapPaths(request)) {
    await page.goto(path);
    const text = (await page.locator('body').innerText()).toLowerCase();
    for (const word of banned) expect(text, `${path}: ${word}`).not.toContain(word.toLowerCase());
  }
  expect((await request.get('/projects/')).status()).toBe(404);
  expect((await request.get('/images/posts/portfolio/init-commerce-1.png')).status()).toBe(404);
});
