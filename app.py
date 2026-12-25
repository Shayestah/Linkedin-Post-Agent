import io
import os
import re
import secrets
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlencode

import requests
import streamlit as st
from groq import Groq
from PIL import Image

# ==============================================================================
# 1. CONFIGURATION & SECRETS MANAGEMENT
# ==============================================================================

LINKEDIN_AUTH_URL = "https://www.linkedin.com/oauth/v2/authorization"
LINKEDIN_TOKEN_URL = "https://www.linkedin.com/oauth/v2/accessToken"
LINKEDIN_USERINFO_URL = "https://api.linkedin.com/v2/userinfo"
LINKEDIN_IMAGES_INIT_URL = "https://api.linkedin.com/rest/images?action=initializeUpload"
LINKEDIN_POSTS_URL = "https://api.linkedin.com/rest/posts"
LINKEDIN_API_VERSION = "202411"

HF_IMAGE_MODEL_URL = (
    "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
)
MAX_LINKEDIN_CHARS = 3000
SAFE_LINKEDIN_CHARS = 2950


def get_secret(key: str, default: str = "") -> str:
    """Safely retrieve configuration from st.secrets with os.getenv fallback."""
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.getenv(key, default).strip()


GROQ_API_KEY = get_secret("GROQ_API_KEY")
HF_API_TOKEN = get_secret("HF_API_TOKEN")
LINKEDIN_CLIENT_ID = get_secret("LINKEDIN_CLIENT_ID")
LINKEDIN_CLIENT_SECRET = get_secret("LINKEDIN_CLIENT_SECRET")
LINKEDIN_REDIRECT_URI = get_secret("LINKEDIN_REDIRECT_URI", "http://localhost:8501")


# ==============================================================================
# 2. LINKEDIN NATIVE UNICODE FORMATTING ENGINE
# ==============================================================================

_BOLD_UPPER = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "𝗔𝗕𝗖𝗗𝗘𝗙𝗚𝗛𝗜𝗝𝗞𝗟𝗠𝗡𝗢𝗣𝗤𝗥𝗦𝗧𝗨𝗩𝗪𝗫𝗬𝗭",
)
_BOLD_LOWER = str.maketrans(
    "abcdefghijklmnopqrstuvwxyz",
    "𝗮𝗯𝗰𝗱𝗲𝗳𝗴𝗵𝗶𝗷𝗸𝗹𝗺𝗻𝗼𝗽𝗾𝗿𝘀𝘁𝘂𝘃𝘄𝘅𝘆𝘇",
)
_BOLD_DIGITS = str.maketrans("0123456789", "𝟬𝟭𝟮𝟯𝟰𝟱𝟲𝟳𝟴𝟵")

_ITALIC_UPPER = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "𝘈𝘉𝘊𝘋𝘌𝘍𝘎𝘏𝘐𝘑𝘒𝘓𝘔𝘕𝘖𝘗𝘘𝘙𝘚𝘛𝘜𝘝𝘞𝘟𝘠𝘡",
)
_ITALIC_LOWER = str.maketrans(
    "abcdefghijklmnopqrstuvwxyz",
    "𝘢𝘣𝘤𝘥𝘦𝘧𝘨𝘩𝘪𝘫𝘬𝘭𝘮𝘯𝘰𝘱𝘲𝘳𝘴𝘵𝘶𝘷𝘸𝘹𝘺𝘻",
)


def _to_unicode_bold(text: str) -> str:
    return text.translate(_BOLD_UPPER).translate(_BOLD_LOWER).translate(_BOLD_DIGITS)


def _to_unicode_italic(text: str) -> str:
    return text.translate(_ITALIC_UPPER).translate(_ITALIC_LOWER)


def format_for_linkedin(raw_text: str) -> str:
    """Convert Markdown bold/italic syntax into Mathematical Sans-Serif Unicode
    characters and normalize spacing for LinkedIn mobile feeds.
    """
    # Convert Markdown headings (### Heading) into bold lines
    formatted = re.sub(
        r"^#{1,6}\s+(.+)$",
        lambda m: _to_unicode_bold(m.group(1).strip()),
        raw_text,
        flags=re.MULTILINE,
    )

    # Convert **bold** segments
    formatted = re.sub(
        r"\*\*(.+?)\*\*",
        lambda m: _to_unicode_bold(m.group(1)),
        formatted,
    )

    # Convert *italic* segments (avoiding bullet list markers at line start)
    formatted = re.sub(
        r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)",
        lambda m: _to_unicode_italic(m.group(1)),
        formatted,
    )

    # Collapse 3+ consecutive newlines into double newlines for clean mobile pacing
    formatted = re.sub(r"\n{3,}", "\n\n", formatted).strip()

    if len(formatted) > SAFE_LINKEDIN_CHARS:
        formatted = formatted[: SAFE_LINKEDIN_CHARS - 3].rsplit(" ", 1)[0] + "..."

    return formatted


# ==============================================================================
# 3. LINKEDIN OAUTH 2.0 (OPENID CONNECT)
# ==============================================================================


def build_linkedin_auth_url() -> str:
    """Generate the LinkedIn 3-legged OAuth authorization URL with CSRF state."""
    if "oauth_state" not in st.session_state:
        st.session_state.oauth_state = secrets.token_urlsafe(24)

    params = {
        "response_type": "code",
        "client_id": LINKEDIN_CLIENT_ID,
        "redirect_uri": LINKEDIN_REDIRECT_URI,
        "state": st.session_state.oauth_state,
        "scope": "openid profile email w_member_social",
    }
    return f"{LINKEDIN_AUTH_URL}?{urlencode(params)}"


def exchange_code_for_token(auth_code: str) -> Dict[str, Any]:
    """Exchange authorization code for an access token."""
    payload = {
        "grant_type": "authorization_code",
        "code": auth_code,
        "redirect_uri": LINKEDIN_REDIRECT_URI,
        "client_id": LINKEDIN_CLIENT_ID,
        "client_secret": LINKEDIN_CLIENT_SECRET,
    }
    resp = requests.post(
        LINKEDIN_TOKEN_URL,
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=20,
    )
    resp.raise_for_status()
    return resp.json()


def fetch_linkedin_profile(access_token: str) -> Dict[str, Any]:
    """Retrieve OpenID Connect user info (sub, name, picture)."""
    resp = requests.get(
        LINKEDIN_USERINFO_URL,
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()


def handle_oauth_callback() -> None:
    """Process OAuth redirect callback and clear query params immediately."""
    query_params = st.query_params
    if "error" in query_params:
        err_desc = query_params.get("error_description", query_params.get("error"))
        st.query_params.clear()
        st.error(f"LinkedIn authorization failed: {err_desc}")
        return

    if "code" not in query_params:
        return

    code = query_params.get("code")
    returned_state = query_params.get("state", "")
    expected_state = st.session_state.get("oauth_state", "")

    # Always clear query params immediately so reruns never reuse an expired code
    st.query_params.clear()

    if expected_state and returned_state != expected_state:
        st.error("Security check failed (OAuth state mismatch). Please try connecting again.")
        return

    try:
        token_data = exchange_code_for_token(code)
        access_token = token_data.get("access_token")
        if not access_token:
            st.error(f"Token response missing access_token: {token_data}")
            return

        profile = fetch_linkedin_profile(access_token)
        st.session_state.linkedin_token = access_token
        st.session_state.linkedin_user = {
            "sub": profile.get("sub"),
            "name": profile.get("name", "LinkedIn Member"),
            "picture": profile.get("picture"),
        }
        st.rerun()
    except requests.HTTPError as exc:
        detail = exc.response.text if exc.response is not None else str(exc)
        st.error(f"LinkedIn OAuth HTTP Error: {detail}")
    except Exception as exc:
        st.error(f"Unexpected error completing LinkedIn sign-in: {exc}")


# ==============================================================================
# 4. GROQ COPYWRITING & IMAGE PROMPT GENERATION
# ==============================================================================


def get_groq_client() -> Groq:
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing. Add it to .streamlit/secrets.toml or environment variables.")
    return Groq(api_key=GROQ_API_KEY)


def call_groq_with_fallback(
    client: Groq,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 1200,
) -> str:
    """Invoke primary Groq model with automatic fallback."""
    models = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "mixtral-8x7b-32768"]
    last_error: Optional[Exception] = None

    for model_name in models:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return completion.choices[0].message.content or ""
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"All Groq models failed. Last error: {last_error}")


def generate_linkedin_copy(topic: str, tone: str, length_target: str) -> str:
    """Generate an SEO-optimized LinkedIn post and format it with native Unicode."""
    client = get_groq_client()

    system_prompt = (
        "You are an elite B2B LinkedIn Ghostwriter, SEO Strategist, and Inbound Growth Expert.\n"
        "Write high-converting, viral-ready LinkedIn posts that drive saves, thoughtful comments, and profile visits.\n\n"
        "STRICT RULES:\n"
        "1. HOOK: Start with a 1-2 line scroll-stopping hook (pattern interrupt, bold insight, or sharp curiosity gap). Never start with 'In today's fast-paced world' or generic fluff.\n"
        "2. FORMATTING: Use short 1-2 sentence paragraphs separated by blank lines for mobile readability. Use **bold** sparingly for section headers or key takeaways. Use clean bullet symbols (• or →) for scannable frameworks.\n"
        "3. SUBSTANCE: Deliver actionable, specific insights, concrete steps, or a relatable micro-story.\n"
        "4. LOW-FRICTION CTA: End with one specific, easy-to-answer question that invites readers to share their perspective in the comments.\n"
        "5. HASHTAGS: Include 3 to 5 relevant, niche-specific hashtags on the final line.\n"
        "6. LENGTH: Keep the entire post strictly between 1,200 and 2,200 characters (never exceed 2,700 characters).\n"
        "7. Output ONLY the post content—no introductory remarks, notes, or markdown code fences."
    )

    user_prompt = (
        f"Topic / Core Idea:\n{topic}\n\n"
        f"Desired Tone: {tone}\n"
        f"Target Length: {length_target}\n"
    )

    raw_post = call_groq_with_fallback(
        client=client,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.72,
        max_tokens=1100,
    )
    return format_for_linkedin(raw_post)


def generate_image_prompt(post_text: str, visual_style: str) -> str:
    """Use Groq to distill the LinkedIn post into an art-directed image prompt."""
    client = get_groq_client()

    system_prompt = (
        "You are an Art Director creating visual concepts for high-performing LinkedIn posts.\n"
        "Read the LinkedIn post and output ONE concise, vivid image generation prompt (40-75 words).\n"
        "CRITICAL CONSTRAINTS:\n"
        "- Explicitly instruct: 'no text, no words, no letters, no watermarks, clean minimalist composition'.\n"
        "- Focus on strong visual metaphors, clear focal point, modern lighting, and cohesive color palette.\n"
        "- Output ONLY the raw image prompt string."
    )

    user_prompt = f"Visual Style: {visual_style}\n\nLinkedIn Post:\n{post_text}"
    return call_groq_with_fallback(
        client=client,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.6,
        max_tokens=180,
    ).strip()


def generate_post_image(image_prompt: str) -> Tuple[bytes, str]:
    """Generate a 1200x628 LinkedIn-optimized image via Hugging Face FLUX.1-schnell."""
    if not HF_API_TOKEN:
        raise ValueError("HF_API_TOKEN is missing. Add a free Hugging Face token or upload an image manually.")

    headers = {
        "Authorization": f"Bearer {HF_API_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "inputs": image_prompt,
        "parameters": {
            "width": 1200,
            "height": 624,
            "num_inference_steps": 4,
        },
    }

    resp = requests.post(HF_IMAGE_MODEL_URL, headers=headers, json=payload, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"Hugging Face Image API returned {resp.status_code}: {resp.text[:300]}")

    # Validate and normalize as clean PNG bytes via Pillow
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue(), "image/png"


# ==============================================================================
# 5. LINKEDIN REST API: IMAGES UPLOAD & POSTS PUBLISHING
# ==============================================================================


def _linkedin_rest_headers(access_token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {access_token}",
        "LinkedIn-Version": LINKEDIN_API_VERSION,
        "X-Restli-Protocol-Version": "2.0.0",
        "Content-Type": "application/json",
    }


def upload_image_to_linkedin(
    access_token: str,
    person_sub: str,
    image_bytes: bytes,
    mime_type: str = "image/png",
) -> str:
    """Execute LinkedIn's 2-step /rest/images upload and return the image URN."""
    owner_urn = f"urn:li:person:{person_sub}"
    init_payload = {"initializeUploadRequest": {"owner": owner_urn}}

    init_resp = requests.post(
        LINKEDIN_IMAGES_INIT_URL,
        headers=_linkedin_rest_headers(access_token),
        json=init_payload,
        timeout=20,
    )
    init_resp.raise_for_status()
    value = init_resp.json().get("value", {})
    upload_url = value.get("uploadUrl")
    image_urn = value.get("image")

    if not upload_url or not image_urn:
        raise RuntimeError(f"Invalid initializeUpload response from LinkedIn: {init_resp.text}")

    put_headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": mime_type or "application/octet-stream",
    }
    put_resp = requests.put(upload_url, headers=put_headers, data=image_bytes, timeout=45)
    put_resp.raise_for_status()

    return image_urn


def publish_post_to_linkedin(
    access_token: str,
    person_sub: str,
    commentary: str,
    image_urn: Optional[str] = None,
) -> Optional[str]:
    """Publish a text or image+text post via LinkedIn's modern /rest/posts API."""
    post_payload: Dict[str, Any] = {
        "author": f"urn:li:person:{person_sub}",
        "commentary": commentary,
        "visibility": "PUBLIC",
        "distribution": {
            "feedDistribution": "MAIN_FEED",
            "targetEntities": [],
            "thirdPartyDistributionChannels": [],
        },
        "lifecycleState": "PUBLISHED",
        "isReshareDisabledByAttribute": False,
    }

    if image_urn:
        post_payload["content"] = {
            "media": {
                "title": "Post Visual",
                "id": image_urn,
            }
        }

    resp = requests.post(
        LINKEDIN_POSTS_URL,
        headers=_linkedin_rest_headers(access_token),
        json=post_payload,
        timeout=25,
    )
    resp.raise_for_status()

    # LinkedIn returns the created post URN in the x-restli-id header
    return resp.headers.get("x-restli-id")


# ==============================================================================
# 6. STREAMLIT UI & SESSION STATE WORKFLOW
# ==============================================================================


def init_session_state() -> None:
    defaults = {
        "linkedin_token": None,
        "linkedin_user": None,
        "generated_post": "",
        "generated_image_bytes": None,
        "generated_image_mime": "image/png",
        "last_image_prompt": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def main() -> None:
    st.set_page_config(
        page_title="LinkedIn Post Agent",
        page_icon="💼",
        layout="wide",
    )

    init_session_state()
    handle_oauth_callback()

    # --- Header & Connection Bar ---
    header_col, auth_col = st.columns([3, 2], vertical_alignment="center")
    with header_col:
        st.title("💼 LinkedIn Post Agent")
        st.caption("Generate SEO-optimized LinkedIn posts, custom AI visuals, and publish in one click.")

    with auth_col:
        if st.session_state.linkedin_token and st.session_state.linkedin_user:
            user = st.session_state.linkedin_user
            u_col1, u_col2 = st.columns([3, 1], vertical_alignment="center")
            with u_col1:
                st.success(f"Connected to LinkedIn as **{user['name']}**")
            with u_col2:
                if st.button("Disconnect", use_container_width=True):
                    st.session_state.linkedin_token = None
                    st.session_state.linkedin_user = None
                    st.rerun()
        else:
            if not LINKEDIN_CLIENT_ID or not LINKEDIN_CLIENT_SECRET:
                st.warning("Configure `LINKEDIN_CLIENT_ID` and `LINKEDIN_CLIENT_SECRET` in secrets.")
            else:
                auth_url = build_linkedin_auth_url()
                st.link_button(
                    "🔗 Connect LinkedIn Account",
                    url=auth_url,
                    type="primary",
                    use_container_width=True,
                )

    st.divider()

    # --- Post & Visual Generator Section ---
    st.subheader("1. Draft Your Topic & Visual Direction")
    topic_input = st.text_area(
        "What do you want to post about?",
        placeholder="Example: Why 90% of AI pilots fail in production—and the 3-step evaluation framework we use before deploying any LLM workflow.",
        height=110,
    )

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 2, 2, 2], vertical_alignment="bottom")
    with ctrl1:
        tone = st.selectbox(
            "Tone",
            ["Thought Leadership", "Tactical How-To", "Contrarian", "Story-Driven"],
        )
    with ctrl2:
        length_target = st.selectbox(
            "Post Length",
            ["Punchy & Scannable (~1,200 chars)", "Deep-Dive Breakdown (~2,000 chars)"],
        )
    with ctrl3:
        visual_style = st.selectbox(
            "Visual Style",
            [
                "Minimalist Editorial Illustration",
                "Modern 3D Isometric Tech Render",
                "Clean Abstract Data Concept",
                "Photorealistic Modern Workspace",
            ],
        )
    with ctrl4:
        include_ai_image = st.checkbox("Generate Matching AI Image", value=True)

    if st.button("✨ Generate Post & Image", type="primary", use_container_width=True):
        if not topic_input.strip():
            st.warning("Please enter a topic or rough idea first.")
        else:
            with st.status("Running LinkedIn Post Agent...", expanded=True) as status:
                try:
                    st.write("✍️ Writing SEO-optimized LinkedIn copy via Groq...")
                    post_copy = generate_linkedin_copy(topic_input.strip(), tone, length_target)
                    st.session_state.generated_post = post_copy

                    if include_ai_image:
                        st.write("🎨 Designing visual concept prompt...")
                        img_prompt = generate_image_prompt(post_copy, visual_style)
                        st.session_state.last_image_prompt = img_prompt

                        st.write("🖼️ Rendering high-resolution LinkedIn visual...")
                        try:
                            img_bytes, img_mime = generate_post_image(img_prompt)
                            st.session_state.generated_image_bytes = img_bytes
                            st.session_state.generated_image_mime = img_mime
                        except Exception as img_exc:
                            st.warning(f"Copy generated, but AI image skipped: {img_exc}")
                    else:
                        st.session_state.generated_image_bytes = None

                    status.update(label="Generation complete!", state="complete", expanded=False)
                except Exception as exc:
                    status.update(label="Generation failed", state="error")
                    st.error(f"Error generating content: {exc}")

    st.divider()

    # --- Side-by-Side Preview, Editor & Publisher ---
    st.subheader("2. Review, Edit & Publish")
    left_col, right_col = st.columns([3, 2], gap="large")

    with left_col:
        edited_post = st.text_area(
            "LinkedIn Post Copy (Unicode-Formatted)",
            value=st.session_state.generated_post,
            height=380,
            key="post_editor_box",
            placeholder="Your formatted LinkedIn post will appear here...",
        )
        st.session_state.generated_post = edited_post

        char_count = len(edited_post)
        if char_count > MAX_LINKEDIN_CHARS:
            st.error(f"Character count: **{char_count:,} / {MAX_LINKEDIN_CHARS:,}** (Exceeds LinkedIn limit!)")
        elif char_count > 2600:
            st.warning(f"Character count: **{char_count:,} / {MAX_LINKEDIN_CHARS:,}** (Approaching limit)")
        else:
            st.caption(f"Character count: **{char_count:,} / {MAX_LINKEDIN_CHARS:,}**")

    with right_col:
        st.markdown("**Post Visual (Optional)**")
        uploaded_file = st.file_uploader(
            "Upload custom image (overrides AI image)",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
        )
        if uploaded_file is not None:
            st.session_state.generated_image_bytes = uploaded_file.getvalue()
            st.session_state.generated_image_mime = uploaded_file.type or "image/png"

        if st.session_state.generated_image_bytes:
            st.image(
                st.session_state.generated_image_bytes,
                caption="Attached LinkedIn Media Preview",
                use_container_width=True,
            )
            btn_c1, btn_c2 = st.columns(2)
            with btn_c1:
                if st.button("🔄 Regenerate Image", use_container_width=True):
                    if not st.session_state.generated_post.strip():
                        st.warning("Generate or write post copy first.")
                    else:
                        with st.spinner("Regenerating visual..."):
                            try:
                                prompt = generate_image_prompt(
                                    st.session_state.generated_post, visual_style
                                )
                                img_bytes, img_mime = generate_post_image(prompt)
                                st.session_state.generated_image_bytes = img_bytes
                                st.session_state.generated_image_mime = img_mime
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Image regeneration failed: {exc}")
            with btn_c2:
                if st.button("🗑️ Remove Image", use_container_width=True):
                    st.session_state.generated_image_bytes = None
                    st.rerun()
        else:
            st.info("No image attached. Your post will publish as text-only unless you generate or upload an image.")

    # --- One-Click Publish Bar ---
    st.markdown("---")
    is_connected = bool(st.session_state.linkedin_token and st.session_state.linkedin_user)
    can_publish = (
        is_connected
        and bool(st.session_state.generated_post.strip())
        and len(st.session_state.generated_post) <= MAX_LINKEDIN_CHARS
    )

    if not is_connected:
        st.info("Connect your LinkedIn account at the top of the page to enable one-click publishing.")

    if st.button("🚀 Publish to LinkedIn", type="primary", disabled=not can_publish, use_container_width=True):
        token = st.session_state.linkedin_token
        sub = st.session_state.linkedin_user["sub"]
        post_text = st.session_state.generated_post.strip()
        img_bytes = st.session_state.generated_image_bytes
        img_mime = st.session_state.generated_image_mime

        with st.status("Publishing to LinkedIn...", expanded=True) as pub_status:
            try:
                image_urn: Optional[str] = None
                if img_bytes:
                    st.write("📤 Uploading image binary to LinkedIn Images API...")
                    image_urn = upload_image_to_linkedin(token, sub, img_bytes, img_mime)
                    st.write(f"✅ Image registered (`{image_urn}`)")

                st.write("📝 Creating post via LinkedIn Posts API...")
                post_urn = publish_post_to_linkedin(token, sub, post_text, image_urn)
                pub_status.update(label="Published to LinkedIn!", state="complete", expanded=False)

                if post_urn:
                    post_url = f"https://www.linkedin.com/feed/update/{post_urn}/"
                    st.success(f"🎉 Your post is live! [View Post on LinkedIn]({post_url})")
                else:
                    st.success("🎉 Your post has been published to LinkedIn!")

            except requests.HTTPError as exc:
                pub_status.update(label="LinkedIn API Error", state="error")
                err_body = exc.response.text if exc.response is not None else str(exc)
                st.error(f"LinkedIn API rejected the request: {err_body}")
            except Exception as exc:
                pub_status.update(label="Publish Failed", state="error")
                st.error(f"Unexpected publishing error: {exc}")


if __name__ == "__main__":
    main()
