import { execSync } from 'node:child_process';
import { readFileSync, rmSync } from 'node:fs';
import { test, expect } from './helpers.mjs';

function build(env) {
  execSync('npx astro build --outDir dist-variant', { stdio: 'pipe', env: { ...process.env, ...env } });
  return readFileSync('dist-variant/index.html', 'utf8');
}
test.afterEach(() => rmSync('dist-variant', { recursive: true, force: true }));

test('build succeeds with GitHub and pub.dev unreachable', async () => {
  test.setTimeout(120_000);
  const html = build({ GITHUB_API_URL: 'http://127.0.0.1:9', PUB_API_URL: 'http://127.0.0.1:9' });
  expect(html).not.toContain('data-figure=');
  expect(html.match(/data-project=/g)).toHaveLength(5);
});

test('setting the booking link embeds the calendar', async () => {
  test.setTimeout(120_000);
  const url = 'https://calendar.google.com/calendar/appointments/schedules/example?gv=true';
  const html = build({ BOOKING_URL: url, GITHUB_API_URL: 'http://127.0.0.1:9', PUB_API_URL: 'http://127.0.0.1:9' });
  expect(html).toContain(`<iframe src="${url}"`);
});
