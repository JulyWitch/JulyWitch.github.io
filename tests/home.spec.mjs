import { test, expect } from './helpers.mjs';

test('hero states what is built, shows the photo and offers a call', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('I build mobile and web apps that ship fast.');
  await expect(page.getByText('Software engineer for teams that need Flutter, React Native or Next.js, with AI built in.')).toBeVisible();
  await expect(page.locator('[data-section="hero"]').getByAltText('Portrait of Sajad Abdollahi')).toBeVisible();
  await expect(page.locator('header').getByRole('link', { name: 'Book a call' })).toBeInViewport();
  const inHero = page.locator('[data-section="hero"]').getByRole('link', { name: 'Book a call' });
  await expect(inHero).toBeInViewport();
  await inHero.click();
  await expect(page.locator('#book')).toBeInViewport();
});

test('sections come in the agreed order, then the footer', async ({ page }) => {
  await page.goto('/');
  const order = await page.$$eval('main > section', (els) => els.map((el) => el.dataset.section || el.id));
  expect(order).toEqual(['hero', 'projects', 'services', 'how', 'posts', 'book']);
  await expect(page.locator('main + footer')).toBeVisible();
  await expect(page.locator('[data-section="services"] h3')).toHaveText(['Mobile apps', 'Web apps and landing pages', 'AI features']);
  await expect(page.locator('[data-section="how"] ol > li')).toHaveCount(3);
});

test('booking: button and embedded calendar, with email and Telegram beside them', async ({ page }) => {
  const url = 'https://calendar.google.com/calendar/appointments/schedules/AcZssZ1iIfCWOKFb7fT18kukl-kKUp5BArqmwH0OUo43m1FF2nNQU4ZuSBxNRG5y80cHCv-E6a5Hsv7f?gv=true';
  await page.goto('/');
  const book = page.locator('#book');
  await expect(book.locator('[data-booking-link]')).toHaveAttribute('href', url);
  await expect(book.locator('iframe')).toHaveAttribute('src', url);
  await expect(book.locator('a[href="mailto:sajad.abdollahi1380@gmail.com"]')).toBeVisible();
  await expect(book.locator('a[href="https://t.me/julywitch"]')).toBeVisible();
});

test('footer has the public contacts and no phone number anywhere', async ({ page }) => {
  await page.goto('/');
  const hrefs = await page.locator('footer a[rel="me"]').evaluateAll((els) => els.map((el) => el.getAttribute('href')));
  expect(hrefs).toEqual([
    'mailto:sajad.abdollahi1380@gmail.com',
    'https://t.me/julywitch',
    'https://github.com/JulyWitch',
    'https://www.linkedin.com/in/sajad-abdollahi-viracode/',
    'https://stackoverflow.com/users/13547175/sajad-abdollahi',
  ]);
  await expect(page.locator('a[href^="tel:"]')).toHaveCount(0);
  expect(await page.locator('body').innerText()).not.toMatch(/(\+98|\b09\d{2})[\s-]?\d{3}[\s-]?\d{4}/);
});

test('dark by default; the light toggle is remembered', async ({ page }) => {
  await page.emulateMedia({ colorScheme: 'light' });
  await page.goto('/');
  const html = page.locator('html');
  await expect(html).toHaveAttribute('data-theme', 'dark');
  const dark = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  await page.getByRole('button', { name: 'Light theme' }).click();
  await expect(html).toHaveAttribute('data-theme', 'light');
  expect(await page.evaluate(() => getComputedStyle(document.body).backgroundColor)).not.toBe(dark);
  await page.reload();
  await expect(html).toHaveAttribute('data-theme', 'light');
  await page.goto('/fa/posts/');
  await expect(html).toHaveAttribute('data-theme', 'light');
});

test('analytics keeps the current property', async ({ page }) => {
  const request = page.waitForRequest((r) => r.url() === 'https://www.googletagmanager.com/gtag/js?id=G-YJFPSE4ZX5');
  await page.goto('/');
  await request;
});

test('the hero terminal answers commands', async ({ page }) => {
  await page.goto('/');
  const term = page.getByRole('group', { name: 'Terminal' });
  await term.getByRole('button', { name: 'stack' }).click();
  await expect(term).toContainText('Flutter, React Native');
  await term.getByRole('textbox').fill('nonsense');
  await term.getByRole('textbox').press('Enter');
  await expect(term).toContainText('command not found');
});
