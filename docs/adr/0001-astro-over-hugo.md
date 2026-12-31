# Rebuild the site in Astro instead of keeping Hugo

The redesign replaces the PaperMod theme, so every layout is rewritten whichever generator is used. We chose Astro with Tailwind because its TypeScript and JSX-like components match the author's React experience, which Go templates do not. It still produces static HTML for GitHub Pages. The cost is rebuilding RSS, search, comments, sitemap and the deploy workflow that Hugo and PaperMod provided. Next.js was rejected as more than a static blog needs.
