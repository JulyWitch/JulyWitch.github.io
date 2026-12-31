import type { APIRoute } from 'astro';
import { sitemap } from '../../lib/sitemap';
import { LANGS } from '../../i18n/ui';

// The previous site's per-language sitemaps, kept for search engines that know them.
export const getStaticPaths = () => LANGS.map((feedlang) => ({ params: { feedlang } }));
export const GET: APIRoute = ({ params, site }) => sitemap(site!, [params.feedlang as 'en' | 'fa']);
