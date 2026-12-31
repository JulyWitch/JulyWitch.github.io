import { getPosts, getTags } from './posts';
import { LANGS, path } from '../i18n/ui';

export async function sitemap(site: URL, langs = LANGS as readonly ('en' | 'fa')[]) {
  const url = (p: string) => new URL(p, site).href;
  const entries: string[] = [];
  for (const lang of langs) {
    for (const page of ['', 'posts/', 'tags/', 'about/', 'search/']) {
      const alternates = LANGS.map((l) => `<xhtml:link rel="alternate" hreflang="${l}" href="${url(path(l, page))}"/>`).join('');
      entries.push(`<url><loc>${url(path(lang, page))}</loc>${alternates}</url>`);
    }
    for (const post of await getPosts(lang)) entries.push(`<url><loc>${url(post.url)}</loc><lastmod>${(post.data.updated ?? post.data.date).toISOString()}</lastmod></url>`);
    // A tag with a single Post repeats that Post, so it is noindex and not listed.
    for (const tag of (await getTags(lang)).filter((t) => t.posts.length > 1)) entries.push(`<url><loc>${url(path(lang, `tags/${tag.slug}/`))}</loc></url>`);
  }
  return new Response(
    `<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">${entries.join('')}</urlset>`,
    { headers: { 'Content-Type': 'application/xml' } },
  );
}
