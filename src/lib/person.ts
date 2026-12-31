import { CONTACT, SITE_URL } from '../config';
import { path, ui, type Lang } from '../i18n/ui';

export const PERSON_ID = `${SITE_URL}/#person`;

/** The site owner, described the same way wherever structured data names them. */
export const person = (lang: Lang) => ({
  '@type': 'Person',
  '@id': PERSON_ID,
  name: ui[lang].name,
  alternateName: [ui[lang === 'en' ? 'fa' : 'en'].name, 'JulyWitch'],
  jobTitle: ui[lang].role,
  description: ui[lang].metaDescription,
  knowsAbout: ['Flutter', 'React Native', 'Next.js', 'TypeScript', 'Node.js'],
  url: new URL(path(lang), SITE_URL).href,
  sameAs: [CONTACT.github, CONTACT.linkedin, CONTACT.stackoverflow, CONTACT.x],
});
