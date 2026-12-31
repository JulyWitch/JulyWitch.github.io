import { visit } from 'unist-util-visit';
import sharp from 'sharp';
import { join } from 'node:path';
import { external } from './external.mjs';

const SHORTCODE = /^\{\{<\s*figure\s+(.*?)\s*>\}\}$/;

/** Renders the `{{< figure src="…" title="…" >}}` shortcode already used in Posts. */
export function remarkFigure() {
  return (tree) => {
    visit(tree, 'paragraph', (node, index, parent) => {
      const text = node.children.map((c) => c.value ?? c.url ?? '').join('');
      const match = text.trim().match(SHORTCODE);
      if (!match) return;
      const attrs = Object.fromEntries([...match[1].matchAll(/(\w+)=["“”]([^"“”]*)["“”]/g)].map((m) => [m[1], m[2]]));
      if (!attrs.src) return;
      // A plain image node, so it gets the same sizing and lazy loading as any other.
      parent.children[index] = { type: 'paragraph', children: [{ type: 'image', url: attrs.src, alt: attrs.title ?? '' }] };
    });
  };
}

/** Adds intrinsic size and lazy loading to local images, so pages do not jump while loading. */
export function rehypeImages() {
  return async (tree) => {
    const images = [];
    // A block body: a returned value would steer the walk, and `false` ends it.
    visit(tree, 'element', (node) => {
      if (node.tagName === 'img') images.push(node);
    });
    await Promise.all(
      images.map(async ({ properties }) => {
        properties.loading = 'lazy';
        properties.decoding = 'async';
        if (String(properties.src).startsWith('/')) {
          const { width, height } = await sharp(join(process.cwd(), 'public', decodeURI(String(properties.src)))).metadata();
          Object.assign(properties, { width, height });
        }
      }),
    );
  };
}

/** Links in Posts and pages that leave the site open in a new tab. */
export function rehypeExternalLinks() {
  return (tree) => {
    visit(tree, 'element', (node) => {
      if (node.tagName === 'a') Object.assign(node.properties, external(String(node.properties.href)));
    });
  };
}
