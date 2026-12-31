import { readFile, writeFile } from 'node:fs/promises';
import redirects from './redirects.mjs';

/**
 * Astro marks redirect pages noindex, which conflicts with their canonical link.
 * GitHub Pages cannot send a 301, so the instant refresh and canonical have to carry the move.
 */
export default {
  name: 'indexable-redirects',
  hooks: {
    'astro:build:done': async ({ dir }) => {
      for (const from of Object.keys(redirects)) {
        const file = new URL(`.${from.split('/').map(encodeURIComponent).join('/')}/index.html`, dir);
        const html = await readFile(file, 'utf8');
        await writeFile(file, html.replace('<meta name="robots" content="noindex">', ''));
      }
    },
  },
};
