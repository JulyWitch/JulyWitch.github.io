# sajadabdollahi.ir

Personal site, built with [Astro](https://astro.build) and Tailwind, hosted on GitHub Pages.

## Commands

```sh
npm ci
npm run build     # static site in dist/, including the search index
npm run preview   # serve dist/ at http://localhost:4321
npm run dev       # live reload; search works only after a build
npx playwright install chromium   # once, before the first test run
npm test          # Playwright against a fresh build
```

## Editing

- **New Post:** add `content/posts/<slug>.en.md` or `<slug>.fa.md` with `title` and `date`.
  Images go in `public/images/`.
- **Booking link, contacts:** `src/config.ts`.
- **Interface and home page text (both languages):** `src/i18n/ui.ts`.
- **Open-source projects:** `src/lib/projects.ts`. Stars and likes are fetched at build time.
- **Old addresses:** `src/lib/redirects.mjs`. The set is closed.
- **Employer names that must never appear:** list them, one per line, in the untracked file
  `tests/employer-denylist.local.txt`; `npm test` checks every page for them.

Colours and type live in `src/styles/global.css`; home page layout in `src/styles/home.css`. `public/og.png` is the social preview image.
