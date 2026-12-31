/** Site-wide settings. Edit values here. */

/**
 * Google Calendar appointment schedule ("Intro call"), in the long form that can be embedded.
 * The BOOKING_URL environment variable overrides it, which the tests use.
 */
export const BOOKING_URL =
  process.env.BOOKING_URL || 'https://calendar.google.com/calendar/appointments/schedules/AcZssZ1iIfCWOKFb7fT18kukl-kKUp5BArqmwH0OUo43m1FF2nNQU4ZuSBxNRG5y80cHCv-E6a5Hsv7f?gv=true';

export const SITE_URL = 'https://sajadabdollahi.ir';

export const CONTACT = {
  email: 'sajad.abdollahi1380@gmail.com',
  telegram: 'https://t.me/julywitch',
  github: 'https://github.com/JulyWitch',
  linkedin: 'https://www.linkedin.com/in/sajad-abdollahi-viracode/',
  stackoverflow: 'https://stackoverflow.com/users/13547175/sajad-abdollahi',
  x: 'https://twitter.com/July_Witch',
};

export const GA_ID = 'G-YJFPSE4ZX5';

export const GISCUS = {
  repo: 'julywitch/discussions',
  repoId: 'R_kgDOMx4hQA',
  category: 'Q&A',
  categoryId: 'DIC_kwDOMx4hQM4CifC3',
};
