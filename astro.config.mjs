// @ts-check
import { defineConfig } from 'astro/config';
import { unified } from '@astrojs/markdown-remark';
import tailwindcss from '@tailwindcss/vite';
import redirects from './src/lib/redirects.mjs';
import indexableRedirects from './src/lib/indexable-redirects.mjs';
import { rehypeExternalLinks, rehypeImages, remarkFigure } from './src/lib/markdown.mjs';

export default defineConfig({
  site: 'https://sajadabdollahi.ir',
  redirects,
  integrations: [indexableRedirects],
  // The CSS is small: inlined, the first paint does not wait for two more requests.
  build: { inlineStylesheets: 'always' },
  markdown: {
    // smartypants off: Post text is shown exactly as written.
    processor: unified({ remarkPlugins: [remarkFigure], rehypePlugins: [rehypeImages, rehypeExternalLinks], smartypants: false }),
    shikiConfig: { themes: { light: 'github-light', dark: 'github-dark' }, defaultColor: false },
  },
  vite: { plugins: [tailwindcss()] },
});
