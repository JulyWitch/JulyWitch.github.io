import type { APIRoute } from 'astro';
import { feed } from '../../lib/feed';
import { langPaths } from '../../i18n/ui';

export const getStaticPaths = () => langPaths();
export const GET: APIRoute = ({ props, site }) => feed(props.lang, site!);
