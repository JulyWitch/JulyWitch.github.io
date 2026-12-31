/** Attributes that open a link to another site in a new tab; none for links that stay here. */
export function external(href) {
  if (!/^https?:\/\//.test(href) || new URL(href).hostname === 'sajadabdollahi.ir') return {};
  return { target: '_blank', rel: 'noopener' };
}
