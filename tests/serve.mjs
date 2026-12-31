// Builds the site and serves it the way GitHub Pages does. Figures come from a local
// stand-in for GitHub and pub.dev, so assertions do not depend on the network.
import { execSync } from 'node:child_process';
import { createServer } from 'node:http';
import { existsSync, readFileSync, statSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';

const root = resolve('dist-test');
const types = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript', '.xml': 'application/xml',
  '.txt': 'text/plain', '.svg': 'image/svg+xml', '.png': 'image/png', '.webp': 'image/webp', '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg', '.ico': 'image/x-icon', '.woff2': 'font/woff2', '.json': 'application/json', '.wasm': 'application/wasm',
};

const figures = createServer((req, res) => {
  res.setHeader('Content-Type', 'application/json');
  res.end(JSON.stringify(req.url.endsWith('/score') ? { likeCount: 77 } : { stargazers_count: 42 }));
}).listen(4401, '127.0.0.1');

const { exec } = await import('node:child_process');
await new Promise((done, fail) => {
  const build = exec('npx astro build --outDir dist-test && npx pagefind --site dist-test', {
    env: { ...process.env, BOOKING_URL: '', GITHUB_API_URL: 'http://127.0.0.1:4401', PUB_API_URL: 'http://127.0.0.1:4401' },
    maxBuffer: 10e6,
  });
  build.stderr.pipe(process.stderr);
  build.on('exit', (code) => (code ? fail(new Error(`build failed: ${code}`)) : done()));
});
figures.close();

createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  let file = join(root, path);
  if (file.startsWith(root) && existsSync(file) && statSync(file).isDirectory()) {
    if (!path.endsWith('/')) {
      res.writeHead(301, { Location: `${encodeURI(path)}/` });
      return res.end();
    }
    file = join(file, 'index.html');
  }
  const found = file.startsWith(root) && existsSync(file);
  if (!found) file = join(root, '404.html');
  res.writeHead(found ? 200 : 404, { 'Content-Type': types[extname(file)] || 'application/octet-stream' });
  res.end(readFileSync(file));
}).listen(4400);
