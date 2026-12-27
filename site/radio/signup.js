const LOOPS_ENDPOINT =
  "https://app.loops.so/api/newsletter-form/cmy35i7h115150kuvhbsowv72";

export async function submitEmail(email, source, userGroup = "ios-waitlist") {
  const body = new URLSearchParams({
    email,
    userGroup,
    source,
  });
  const res = await fetch(LOOPS_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body,
  });
  if (res.status === 429) return { ok: false, reason: "rate_limited" };
  if (!res.ok) return { ok: false, reason: "error" };
  try {
    const data = await res.json();
    if (data && data.success === false) return { ok: false, reason: "error" };
  } catch {
    // Non-JSON 2xx response is still considered accepted.
  }
  return { ok: true };
}
