// Popularity figures, fetched once per build. A source that is down or rate-limited
// yields null and the card simply shows no figure; the build never fails over it.
const GITHUB_API = process.env.GITHUB_API_URL || 'https://api.github.com';
const PUB_API = process.env.PUB_API_URL || 'https://pub.dev/api';

const cache = new Map<string, Promise<number | null>>();

function fetchNumber(url: string, field: string, headers: Record<string, string> = {}) {
  let result = cache.get(url);
  if (!result) {
    result = fetch(url, { headers, signal: AbortSignal.timeout(8000) })
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((json) => (typeof json[field] === 'number' ? (json[field] as number) : null))
      .catch((error) => {
        console.warn(`[figures] no figure from ${url}: ${error.message}`);
        return null;
      });
    cache.set(url, result);
  }
  return result;
}

export function githubStars(repo: string) {
  const headers: Record<string, string> = { Accept: 'application/vnd.github+json', 'User-Agent': 'site-build' };
  // Only send the token to GitHub itself.
  if (process.env.GITHUB_TOKEN && GITHUB_API === 'https://api.github.com') {
    headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN}`;
  }
  return fetchNumber(`${GITHUB_API}/repos/${repo}`, 'stargazers_count', headers);
}

export const pubLikes = (name: string) => fetchNumber(`${PUB_API}/packages/${name}/score`, 'likeCount');
