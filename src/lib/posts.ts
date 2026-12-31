import { getCollection, type CollectionEntry } from 'astro:content';
import { path, type Lang } from '../i18n/ui';

export type Post = CollectionEntry<'posts'> & { lang: Lang; slug: string; url: string };

export async function getPosts(lang: Lang): Promise<Post[]> {
  const all = await getCollection('posts', (p) => !p.data.draft);
  return all
    .map((p) => {
      const l: Lang = p.id.endsWith('.fa') ? 'fa' : 'en';
      const slug = p.id.replace(/\.(en|fa)$/, '');
      return { ...p, lang: l, slug, url: path(l, `posts/${slug}/`) };
    })
    .filter((p) => p.lang === lang)
    .sort((a, b) => b.data.date.getTime() - a.data.date.getTime());
}

/** Same slugs the previous (Hugo) site used, so old tag addresses can redirect. */
export const tagSlug = (tag: string) =>
  tag
    .trim()
    .toLowerCase()
    .replace(/\u200c/g, '')
    .replace(/\s+/g, '-')
    .replace(/[^\p{L}\p{M}\p{N}_-]/gu, '');

export async function getTags(lang: Lang) {
  const tags = new Map<string, { slug: string; name: string; posts: Post[] }>();
  for (const post of await getPosts(lang)) {
    for (const name of post.data.tags ?? []) {
      const slug = tagSlug(name);
      if (!slug) continue;
      const entry = tags.get(slug) ?? { slug, name, posts: [] };
      entry.posts.push(post);
      tags.set(slug, entry);
    }
  }
  return [...tags.values()].sort((a, b) => b.posts.length - a.posts.length || a.name.localeCompare(b.name));
}

export const formatDate = (date: Date, lang: Lang) =>
  new Intl.DateTimeFormat(lang === 'fa' ? 'fa-IR' : 'en-US', { dateStyle: 'long', timeZone: 'UTC' }).format(date);

export const formatNumber = (n: number, lang: Lang) => new Intl.NumberFormat(lang === 'fa' ? 'fa-IR' : 'en-US').format(n);

export const readingMinutes = (post: Post) => Math.max(1, Math.round((post.body ?? '').split(/\s+/).length / 200));
