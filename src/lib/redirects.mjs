// Every address of the previous (Hugo) site that moved. The set is closed: add nothing for new Posts.
const enPosts = ['neovim-experience', 'nlp-brief', 'over-refactoring-effects', 'vscode-plugins'];
const faPosts = ['bypass-sanctions', 'etc-principle', 'tracer-bullets'];
const enTags = [
  'cheatsheet', 'dry-vs-lob', 'machine-learning', 'natural-language-processing', 'neovim-experience',
  'neovim', 'nlp', 'nvim', 'over-refactor', 'refactor-hell', 'refactor', 'vscode-plugins', 'vscode',
];
const faTags = [
  '403', 'bypass-dns', 'bypass', 'etc', 'shecan', 'دور-زدن-تحریم', 'آموزش', 'آموزشی', 'نرمافزار', 'برنامهنویسی',
];

const redirects = {
  // Old English addresses move to the root.
  '/en': '/',
  '/en/page/1': '/',
  '/en/posts': '/posts/',
  '/en/posts/page/1': '/posts/',
  '/en/search': '/search/',
  '/en/tags': '/tags/',
  '/en/categories': '/posts/',
  '/en/series': '/posts/',
  // Old Persian addresses move under /fa/. /, /posts/, /tags/, /search/ and /about/
  // are now the English pages themselves, each with a switch to Persian.
  '/page/1': '/',
  '/posts/page/1': '/posts/',
  '/categories': '/fa/posts/',
  '/series': '/fa/posts/',
};

for (const slug of enPosts) redirects[`/en/posts/${slug}`] = `/posts/${slug}/`;
for (const slug of faPosts) redirects[`/posts/${slug}`] = `/fa/posts/${slug}/`;
for (const tag of enTags) {
  redirects[`/en/tags/${tag}`] = `/tags/${tag}/`;
  redirects[`/en/tags/${tag}/page/1`] = `/tags/${tag}/`;
}
for (const tag of faTags) {
  redirects[`/tags/${tag}`] = `/fa/tags/${tag}/`;
  redirects[`/tags/${tag}/page/1`] = `/fa/tags/${tag}/`;
}

/** Old feed addresses keep serving a feed (a redirect page would break feed readers). */
export const legacyFeeds = [
  { path: undefined, lang: 'fa' },
  { path: 'posts', lang: 'fa' },
  { path: 'en', lang: 'en' },
  { path: 'en/posts', lang: 'en' },
  ...faTags.map((tag) => ({ path: `tags/${tag}`, lang: 'fa', tag })),
  ...enTags.map((tag) => ({ path: `en/tags/${tag}`, lang: 'en', tag })),
  // Feeds of the previous site's empty taxonomies.
  { path: 'tags', lang: 'fa' },
  { path: 'categories', lang: 'fa' },
  { path: 'series', lang: 'fa' },
  { path: 'en/tags', lang: 'en' },
  { path: 'en/categories', lang: 'en' },
  { path: 'en/series', lang: 'en' },
];

/** Posts whose comment threads are keyed by their previous pathname. */
export const legacyCommentTerms = Object.fromEntries([
  ...enPosts.map((slug) => [`${slug}.en`, `en/posts/${slug}/`]),
  ...faPosts.map((slug) => [`${slug}.fa`, `posts/${slug}/`]),
]);

export default redirects;
