import type { APIRoute } from 'astro';
import { feed } from '../../lib/feed';
import { legacyFeeds } from '../../lib/redirects.mjs';

// Feed addresses of the previous site.
export const getStaticPaths = () => legacyFeeds.map(({ path, ...props }) => ({ params: { path }, props }));
export const GET: APIRoute = ({ props, site }) => feed(props.lang, site!, props.tag);
