import rss from '@astrojs/rss';
import { getPosts, tagSlug } from './posts';
import { path, ui, type Lang } from '../i18n/ui';

export async function feed(lang: Lang, site: URL, tag?: string) {
  const posts = (await getPosts(lang)).filter((p) => !tag || p.data.tags?.some((name) => tagSlug(name) === tag));
  return rss({
    title: `${ui[lang].name}: ${ui[lang].blog}`,
    description: ui[lang].blogDescription,
    site: new URL(path(lang), site),
    customData: `<language>${lang}</language>`,
    items: posts.map((p) => ({ title: p.data.title, link: p.url, pubDate: p.data.date, description: p.data.description || undefined })),
  });
}
