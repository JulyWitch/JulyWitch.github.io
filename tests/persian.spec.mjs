import { test, expect } from './helpers.mjs';

test('the Persian site is right-to-left in Vazirmatn', async ({ page }) => {
  for (const path of ['/fa/', '/fa/posts/', '/fa/tags/', '/fa/tags/etc/', '/fa/posts/tracer-bullets/', '/fa/about/', '/fa/search/']) {
    const response = await page.goto(path);
    expect(response.status(), path).toBe(200);
    await expect(page.locator('html')).toHaveAttribute('lang', 'fa');
    await expect(page.locator('html')).toHaveAttribute('dir', 'rtl');
    await expect(page.locator('body')).toHaveCSS('font-family', /Vazirmatn/);
  }
  await page.evaluate(() => document.fonts.ready);
  expect(await page.evaluate(() => [...document.fonts].some((f) => f.family.includes('Vazirmatn') && f.status === 'loaded'))).toBe(true);
});

test('English is the default and the language switch works both ways', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('html')).toHaveAttribute('lang', 'en');
  await expect(page.locator('html')).toHaveAttribute('dir', 'ltr');
  await page.locator('header [data-lang-switch]:visible').click();
  await expect(page).toHaveURL('/fa/');
  await page.locator('header [data-lang-switch]:visible').click();
  await expect(page).toHaveURL('/');
  await page.goto('/about/');
  await page.locator('header [data-lang-switch]:visible').click();
  await expect(page).toHaveURL('/fa/about/');
  // A Post exists in one language only, so the switch leads to the other blog.
  await page.goto('/posts/nlp-brief/');
  await page.locator('header [data-lang-switch]:visible').click();
  await expect(page).toHaveURL('/fa/posts/');
});
