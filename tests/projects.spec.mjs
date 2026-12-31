import { test, expect } from './helpers.mjs';

const expected = [
  ['Fastest icon search engine', 'https://icons-search.sajadabdollahi.ir', 'stars', '42'],
  ['Dururu', 'https://github.com/JulyWitch/Dururu', 'stars', '42'],
  ['Theos', 'https://theos-sajad.netlify.app/', 'stars', '42'],
  ['animated_snack_bar', 'https://pub.dev/packages/animated_snack_bar', 'likes', '77'],
  ['slidable_text_field', 'https://github.com/JulyWitch/slidable_text_field', 'stars', '42'],
];

test('five project cards link to their source and show fetched figures', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('[data-project]')).toHaveCount(5);
  for (const [name, href, kind, value] of expected) {
    const card = page.locator(`[data-project="${name}"]`);
    await expect(card.locator('[data-primary]')).toHaveAttribute('href', href);
    await expect(card.locator('[data-figure]')).toHaveAttribute('data-figure', kind);
    await expect(card.locator('[data-figure] b')).toHaveText(value);
  }
});

test('screenshots load, are framed and described', async ({ page }) => {
  await page.goto('/');
  const images = page.locator('[data-project] img');
  expect(await images.count()).toBeGreaterThanOrEqual(4);
  for (const image of await images.all()) {
    await image.scrollIntoViewIfNeeded();
    await expect.poll(() => image.evaluate((el) => el.complete && el.naturalWidth > 0)).toBe(true);
    expect((await image.getAttribute('alt')).length).toBeGreaterThan(20);
  }
  for (const name of ['Dururu', 'Fastest icon search engine', 'Theos']) {
    await expect(page.locator(`[data-project="${name}"] img`)).toHaveCount(1);
  }
});

test('the hero enters on load and rests for reduced motion', async ({ page }) => {
  await page.goto('/');
  const rising = () => page.locator('.term').evaluate((el) => getComputedStyle(el).animationName);
  expect(await rising()).toBe('rise');
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.reload();
  expect(await rising()).toBe('none');
  await expect.poll(() => page.evaluate(() => document.getAnimations().filter((a) => a.playState === 'running').length)).toBe(0);
});
