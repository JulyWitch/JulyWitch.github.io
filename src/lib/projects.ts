import type { ImageMetadata } from 'astro';
import { githubStars, pubLikes } from './figures';
import type { Lang } from '../i18n/ui';

import iconsShot from '../assets/shots/icons.webp';
import slidableShot from '../assets/shots/slidable.webp';
import theosShot from '../assets/shots/theos.webp';
import dururuShot from '../assets/shots/dururu-album.webp';

export interface Project {
  name: string;
  repo: string;
  href: string;
  /** Where `href` leads. */
  destination: 'live' | 'pub.dev' | 'GitHub';
  stack: string;
  figure: () => Promise<{ kind: 'stars' | 'likes'; value: number | null }>;
  description: Record<Lang, string>;
  shot?: { kind: 'browser' | 'phone' | 'plain'; image: ImageMetadata; url?: string; alt: Record<Lang, string> };
}

const stars = (repo: string) => async () => ({ kind: 'stars' as const, value: await githubStars(repo) });

// Persian (`fa`) descriptions and alt texts are DRAFTS for the site owner to review.
export const projects: Project[] = [
  {
    name: 'Fastest icon search engine',
    repo: 'JulyWitch/fastest-icon-search-engine',
    href: 'https://icons-search.sajadabdollahi.ir',
    destination: 'live',
    stack: 'Preact, TypeScript',
    figure: stars('JulyWitch/fastest-icon-search-engine'),
    description: {
      en: 'Search icon libraries entirely in the browser: an inverted index packed into a compact binary file, with no search server.',
      fa: 'جستجوی کتابخانه‌های آیکون کاملاً در مرورگر: یک نمایه‌ی معکوس فشرده در قالب دودویی، بدون سرور جستجو.',
    },
    shot: {
      kind: 'browser',
      image: iconsShot,
      url: 'icons-search.sajadabdollahi.ir',
      alt: {
        en: 'The icon search engine showing results for "rocket" with one icon previewed',
        fa: 'موتور جستجوی آیکون با نتایج واژه‌ی rocket و پیش‌نمایش یکی از آیکون‌ها',
      },
    },
  },
  {
    name: 'Dururu',
    repo: 'JulyWitch/Dururu',
    href: 'https://github.com/JulyWitch/Dururu',
    destination: 'GitHub',
    stack: 'Flutter, Android',
    figure: stars('JulyWitch/Dururu'),
    description: {
      en: 'A music player for Subsonic servers that streams your own library, with playlists, lyrics and a play queue.',
      fa: 'پخش‌کننده‌ی موسیقی برای سرورهای Subsonic که کتابخانه‌ی خودتان را پخش می‌کند؛ با فهرست پخش، متن ترانه و صف پخش.',
    },
    shot: {
      kind: 'phone',
      image: dururuShot,
      alt: {
        en: 'Dururu on an Android phone, showing an album and its track list from a public demo server',
        fa: 'برنامه‌ی Dururu روی گوشی اندروید با فهرست آهنگ‌های یک آلبوم از سرور نمایشی عمومی',
      },
    },
  },
  {
    name: 'Theos',
    repo: 'JulyWitch/theos',
    href: 'https://theos-sajad.netlify.app/',
    destination: 'live',
    stack: 'React, TypeScript',
    figure: stars('JulyWitch/theos'),
    description: {
      en: 'An online parser for IoT payloads: describe a struct, paste hex or a buffer, and read the values.',
      fa: 'تجزیه‌گر آنلاین داده‌های IoT: ساختار را تعریف کنید، hex یا buffer را بچسبانید و مقدارها را بخوانید.',
    },
    shot: {
      kind: 'browser',
      image: theosShot,
      url: 'theos-sajad.netlify.app',
      alt: {
        en: 'Theos turning a hex payload into named field values',
        fa: 'برنامه‌ی Theos که داده‌ی hex را به مقدار فیلدهای نام‌دار تبدیل می‌کند',
      },
    },
  },
  {
    name: 'animated_snack_bar',
    repo: 'JulyWitch/animated_snack_bar',
    href: 'https://pub.dev/packages/animated_snack_bar',
    destination: 'pub.dev',
    stack: 'Flutter package',
    figure: async () => ({ kind: 'likes' as const, value: await pubLikes('animated_snack_bar') }),
    description: {
      en: 'Animated snack bars for Flutter, drawn straight onto overlays, in several styles.',
      fa: 'اسنک‌بارهای متحرک برای Flutter در چند سبک، که مستقیم روی overlay نمایش داده می‌شوند.',
    },
  },
  {
    name: 'slidable_text_field',
    repo: 'JulyWitch/slidable_text_field',
    href: 'https://github.com/JulyWitch/slidable_text_field',
    destination: 'GitHub',
    stack: 'Flutter package',
    figure: stars('JulyWitch/slidable_text_field'),
    shot: {
      kind: 'plain',
      image: slidableShot,
      alt: {
        en: 'The slidable text field set to an amount, with its slider and percentage',
        fa: 'فیلد متنی اسلایدری روی یک مبلغ، همراه با اسلایدر و درصد',
      },
    },
    description: {
      en: 'A text field combined with a slider, so typing an amount and dragging to it feel like one control.',
      fa: 'ترکیب فیلد متنی و اسلایدر، تا تایپ کردن یک مبلغ و کشیدن تا آن مثل یک کنترل واحد باشد.',
    },
  },
];
