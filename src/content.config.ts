import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

// Files are named <slug>.en.md or <slug>.fa.md; a file without a language suffix is English.
const fileId = ({ entry }: { entry: string }) => entry.replace(/\.md$/, '');

const posts = defineCollection({
  loader: glob({ pattern: ['*.md', '!_*'], base: './content/posts', generateId: fileId }),
  schema: z.object({
    title: z.string().trim(),
    date: z.coerce.date(),
    updated: z.coerce.date().nullish(),
    description: z.string().nullish(),
    tags: z.array(z.coerce.string()).nullish(),
    draft: z.boolean().default(false),
    comments: z.boolean().default(true),
    cover: z.object({ image: z.string(), alt: z.string().nullish() }).nullish(),
  }),
});

const about = defineCollection({
  loader: glob({ pattern: 'index.*.md', base: './content/about', generateId: fileId }),
  schema: z.object({ title: z.string() }),
});

export const collections = { posts, about };
