"""Generate stratified, leak-free routing datasets for ZeroBrick.

Produces ChatML-formatted JSONL splits in ``data/``:
- ``data/train.jsonl``
- ``data/val.jsonl``
- ``data/test.jsonl``

Design goals:
1. Balanced binary routing between ``fast_vision`` and ``reasoning_planner``.
2. 50/50 mix of pure-instruction inputs and state-aware inputs
   (``active_app``, ``prev_status``, ``visible_ui_hints``).
3. Contrastive pairs where identical click instructions route differently
   depending on ``prev_status`` or ``visible_ui_hints``.
4. Category-stratified group splitting so every category appears in
   train/val/test while keeping every ``group_key`` strictly in one split.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42

SYSTEM_PROMPT = (
    "You are ZeroBrick, a low-latency router for a computer-use GUI agent.\n"
    "Output ONLY one route label:\n"
    "- fast_vision: single-step visible GUI action (click visible item, type, scroll, hotkey).\n"
    "- reasoning_planner: multi-step/complex task, hidden/nested UI, or recovery after failure/missing element."
)

DESKTOP_APPS = [
    "Chrome",
    "Edge",
    "VS Code",
    "File Explorer",
    "Microsoft Word",
    "Excel",
    "Slack",
    "Discord",
    "Spotify",
    "Notepad",
    "Windows Settings",
    "Adobe Acrobat",
    "Figma",
    "Notion",
    "Postman",
    "Terminal",
    "Zoom",
    "Outlook",
]

ATOMIC_CLICK_TARGETS = [
    ("Save", "button"),
    ("Cancel", "button"),
    ("Close", "button"),
    ("Submit", "button"),
    ("Next", "button"),
    ("Back", "button"),
    ("Continue", "button"),
    ("Apply", "button"),
    ("Confirm", "button"),
    ("OK", "button"),
    ("Retry", "button"),
    ("Refresh", "icon"),
    ("Search", "bar"),
    ("Home", "tab"),
    ("Downloads", "tab"),
    ("Notifications", "bell icon"),
    ("Play", "button"),
    ("Pause", "button"),
    ("Mute", "icon"),
    ("Share", "button"),
    ("Copy", "icon"),
    ("Paste", "button"),
    ("New Tab", "plus icon"),
    ("Minimize", "window button"),
    ("Maximize", "window button"),
    ("Sign In", "button"),
    ("Log Out", "button"),
    ("Upload", "button"),
    ("Download", "button"),
    ("Delete", "trash icon"),
    ("Edit", "pencil icon"),
    ("Filter", "button"),
    ("Sort", "dropdown"),
    ("Zoom In", "icon"),
    ("Zoom Out", "icon"),
    ("Accept All", "cookie button"),
    ("Skip", "button"),
    ("Send", "button"),
    ("Attach", "paperclip icon"),
    ("Bookmarks", "star icon"),
    ("Reply", "button"),
    ("Forward", "arrow button"),
    ("Undo", "icon"),
    ("Redo", "icon"),
    ("Print", "icon"),
    ("Preview", "button"),
    ("Rename", "button"),
    ("Duplicate", "button"),
    ("Pin", "pin icon"),
    ("Unpin", "icon"),
    ("Star", "icon"),
    ("Like", "button"),
    ("Subscribe", "button"),
    ("Connect", "button"),
    ("Disconnect", "button"),
    ("Finish", "button"),
    ("Done", "button"),
    ("Got It", "button"),
    ("Allow", "permission button"),
    ("Block", "button"),
]

CLICK_PHRASES = [
    "Click the {target} {kind}",
    "Click on {target}",
    "Tap {target}",
    "Press the {target} {kind}",
    "Hit {target}",
    "Select the {target} {kind}",
    "Click {target} on the screen",
    "Click {target} right there",
]

TYPE_INPUTS = [
    ("quarterly report 2026", "search box", "File Explorer"),
    ("hello@zerobrick.ai", "email field", "Chrome"),
    ("Project ZeroBrick", "title input", "Notion"),
    ("localhost:8000", "address bar", "Edge"),
    ("pip install unsloth", "terminal prompt", "Terminal"),
    ("invoice_march.pdf", "filename box", "Adobe Acrobat"),
    ("123456", "verification code field", "Chrome"),
    ("Meeting notes", "subject line", "Outlook"),
    ("Dark theme", "filter box", "VS Code"),
    ("python router.py", "command input", "Terminal"),
    ("Q4 Revenue", "sheet name box", "Excel"),
    ("Satabda Gogoi", "name field", "Chrome"),
    ("https://github.com", "URL bar", "Chrome"),
    ("bugfix/router", "branch filter", "VS Code"),
    ("127.0.0.1", "host input", "Postman"),
    ("Updated draft", "comment box", "Figma"),
    ("09:30 AM", "time input", "Outlook"),
    ("status:open", "issue search bar", "Chrome"),
    ("readme.md", "quick open bar", "VS Code"),
    ("Final proposal", "document title", "Microsoft Word"),
]

TYPE_PHRASES = [
    "Type '{text}' into the {field}",
    "Enter '{text}' in the {field}",
    "Write '{text}' inside the {field}",
    "Fill the {field} with '{text}'",
    "Input '{text}' into the {field}",
]

SIMPLE_NON_CLICK_ACTIONS = [
    ("Scroll down on the current page", "scroll_down", "Chrome"),
    ("Scroll up to the top of the screen", "scroll_up", "Edge"),
    ("Scroll left in the spreadsheet", "scroll_left", "Excel"),
    ("Scroll right to view the remaining columns", "scroll_right", "Excel"),
    ("Scroll down through the chat messages", "scroll_chat", "Slack"),
    ("Scroll up in the terminal output", "scroll_term", "Terminal"),
    ("Press Ctrl+S to save the current file", "hotkey_save", "VS Code"),
    ("Press Ctrl+C to copy the selected text", "hotkey_copy", "Notepad"),
    ("Press Ctrl+V to paste from clipboard", "hotkey_paste", "Microsoft Word"),
    ("Press Escape to dismiss the popup", "hotkey_esc", "Chrome"),
    ("Press Enter to submit the focused input", "hotkey_enter", "Terminal"),
    ("Press Ctrl+F to open the find bar", "hotkey_find", "Chrome"),
    ("Press Ctrl+Z to undo the last edit", "hotkey_undo", "Figma"),
    ("Press Ctrl+T to open a new browser tab", "hotkey_newtab", "Chrome"),
    ("Press Ctrl+W to close the active tab", "hotkey_closetab", "Edge"),
    ("Double-click the report.pdf file icon", "dblclick_report", "File Explorer"),
    ("Double-click the Setup.exe icon", "dblclick_setup", "File Explorer"),
    ("Right-click the selected folder", "rclick_folder", "File Explorer"),
    ("Hover over the Help icon", "hover_help", "Figma"),
    ("Check the 'Remember me' checkbox", "check_remember", "Chrome"),
    ("Uncheck the 'Auto-play' toggle", "uncheck_autoplay", "Spotify"),
    ("Click inside the main code editor", "focus_editor", "VS Code"),
    ("Drag the volume slider slightly to the right", "drag_volume", "Spotify"),
    ("Click the first item in the search dropdown", "click_first_dropdown", "Chrome"),
]

MULTI_STEP_TASKS = [
    ("Open Chrome, log into my email, download the latest invoice, and save it to Desktop", "Chrome"),
    ("Compare the prices on two shopping tabs and add the cheaper item to the cart", "Chrome"),
    ("Find why my Wi-Fi keeps disconnecting and switch the adapter to manual DNS 1.1.1.1", "Windows Settings"),
    ("Clean up my Downloads folder by moving all PNG and JPG files into Pictures", "File Explorer"),
    ("Open VS Code, create a new Python script, write a hello world test, and run it", "VS Code"),
    ("Take a screenshot of the chart, paste it into Word, and export the document as PDF", "Microsoft Word"),
    ("Check if any background app is using high CPU and close the one causing lag", "Windows Settings"),
    ("Collect the last three PDF receipts from Slack and upload them to Google Drive", "Slack"),
    ("Rename every file in the Invoices folder to include today's date", "File Explorer"),
    ("Find the duplicate contacts in Outlook and merge them carefully", "Outlook"),
    ("Log out of the personal account, switch to the work profile, and sync extensions", "Chrome"),
    ("Set up a new local Python virtual environment and install requirements from the repo", "Terminal"),
    ("Read the error message in the terminal, search for the fix in the browser, and apply it", "VS Code"),
    ("Verify whether port 8000 is already occupied before starting the API server", "Terminal"),
    ("Fill out the multi-page onboarding form using the details from my resume PDF", "Chrome"),
    ("Check calendar availability for Friday afternoon and schedule a 30-minute call", "Outlook"),
    ("Download the monthly bank statement, extract the totals into Excel, and save it", "Excel"),
    ("Troubleshoot why audio isn't playing through Bluetooth headphones and switch output", "Windows Settings"),
    ("Archive all unread promotional emails older than 30 days", "Outlook"),
    ("Create a new GitHub repository in the browser and copy its HTTPS clone URL", "Chrome"),
    ("Open Task Manager, inspect startup apps, and disable heavy unused programs", "Windows Settings"),
    ("Locate the missing DLL warning and install the matching Visual C++ redistributable", "Edge"),
    ("Convert all DOCX files in the folder to PDF and zip them together", "File Explorer"),
    ("Review pull request comments in Chrome and fix the failing lint line in VS Code", "VS Code"),
    ("Update the proxy configuration and verify that curl can reach HuggingFace", "Terminal"),
    ("If the download finished, extract the zip archive and open the README", "File Explorer"),
    ("Check whether dark mode is enabled across both Windows and Chrome and align them", "Windows Settings"),
    ("Back up the config directory to OneDrive before resetting application preferences", "File Explorer"),
    ("Search my emails for the flight confirmation and add departure time to Calendar", "Outlook"),
    ("Close all tabs except pinned ones, then bookmark the remaining workspace", "Chrome"),
    ("Inspect the Postman response payload, copy the bearer token, and update the .env file", "Postman"),
    ("Export the Figma frames as SVG, optimize them, and move them into the assets folder", "Figma"),
    ("Check which Slack channels mention 'ZeroBrick' and summarize the action items in Notion", "Slack"),
    ("Install the missing Python dependency and re-run pytest until all tests pass", "Terminal"),
    ("Find the corrupted row in the CSV file, fix the date format, and re-import into Excel", "Excel"),
    ("Configure git user name and email globally, then push the initial branch to origin", "Terminal"),
    ("Search the Notion workspace for Q4 OKRs and copy the owner list into a new email", "Notion"),
    ("Debug why the Zoom microphone is muted by checking both Zoom and Windows sound settings", "Zoom"),
    ("Download the dataset archive from HuggingFace and verify its SHA256 checksum", "Terminal"),
    ("Sign the PDF contract on page 4, flatten the annotations, and email it back", "Adobe Acrobat"),
    ("Clear browser site data for localhost without signing out of other websites", "Chrome"),
    ("Find the oldest log file larger than 100 MB and archive it", "File Explorer"),
    ("Merge two Excel sheets by customer ID and highlight mismatched balances", "Excel"),
    ("Check if Docker Desktop is running and restart the stuck container", "Terminal"),
    ("Create a calendar invite with a Zoom link and send it to the engineering group", "Outlook"),
    ("Inspect network requests in DevTools to see why the login API returns 401", "Chrome"),
    ("Move all screenshots from Desktop into a dated subfolder inside Pictures", "File Explorer"),
    ("Compare two versions of the contract in Word and accept only formatting changes", "Microsoft Word"),
    ("Set up auto-forwarding rules in Outlook for receipts from billing@vendor.com", "Outlook"),
    ("Find the unused VS Code extensions slowing down startup and disable them", "VS Code"),
]

MULTI_STEP_VARIATIONS = [
    "{task}",
    "Can you {lower_task}",
    "Please help me {lower_task}",
    "Goal: {task}",
    "Step by step, {lower_task}",
]

HIDDEN_MENU_TASKS = [
    ("Enable hardware acceleration inside advanced browser settings", "hidden_hw_accel", "Chrome"),
    ("Disable third-party cookies in privacy and security preferences", "hidden_cookies", "Chrome"),
    ("Revoke old OAuth app permissions under account security", "hidden_oauth", "Chrome"),
    ("Turn on developer mode in system settings", "hidden_dev_mode", "Windows Settings"),
    ("Export the workbook as a password-protected PDF", "hidden_export_pwd", "Excel"),
    ("Change the default microphone input device in audio preferences", "hidden_mic", "Zoom"),
    ("Clear only cached images and files from the last 24 hours", "hidden_clear_cache", "Edge"),
    ("Enable two-factor authentication using an authenticator app", "hidden_2fa", "Chrome"),
    ("Show hidden files and file name extensions in folder options", "hidden_extensions", "File Explorer"),
    ("Configure custom DNS-over-HTTPS in network security settings", "hidden_doh", "Edge"),
    ("Turn off telemetry and diagnostic data sharing", "hidden_telemetry", "VS Code"),
    ("Set custom keyboard shortcuts inside editor keybindings", "hidden_keybindings", "VS Code"),
    ("Change page margins to narrow and switch orientation to landscape", "hidden_margins", "Microsoft Word"),
    ("Find the API key rotation option inside workspace billing", "hidden_api_key", "Postman"),
    ("Enable automatic cloud backup for local drafts", "hidden_cloud_backup", "Notion"),
    ("Switch the rendering backend from OpenGL to Vulkan in advanced flags", "hidden_vulkan", "Chrome"),
    ("Turn off startup launch in app background preferences", "hidden_startup_app", "Discord"),
    ("Locate the export telemetry logs button in diagnostics", "hidden_diag_logs", "Slack"),
    ("Set notification quiet hours for weekends only", "hidden_quiet_hours", "Slack"),
    ("Change default download folder to D:\\Downloads", "hidden_dl_folder", "Chrome"),
    ("Find where to unlink the connected Dropbox integration", "hidden_dropbox", "Notion"),
    ("Adjust font ligatures and tab size in workspace JSON settings", "hidden_ligatures", "VS Code"),
    ("Enable compact density mode hidden in appearance menu", "hidden_compact_mode", "Outlook"),
    ("Reset layout panels back to factory defaults", "hidden_reset_layout", "Figma"),
    ("Turn on virtual background green screen under advanced video settings", "hidden_greenscreen", "Zoom"),
    ("Disable hardware media key handling in experimental browser flags", "hidden_media_keys", "Edge"),
    ("Configure SSL certificate verification off for local self-signed requests", "hidden_ssl_verify", "Postman"),
    ("Enable high-quality lossless streaming in audio preferences", "hidden_lossless", "Spotify"),
    ("Set automatic spellcheck dictionary to British English in proofing options", "hidden_proofing", "Microsoft Word"),
    ("Find the archive workspace button buried in danger zone settings", "hidden_archive_ws", "Notion"),
    ("Turn on grid snap and pixel preview in canvas view options", "hidden_pixel_grid", "Figma"),
    ("Change default terminal profile to PowerShell 7 in editor settings", "hidden_term_profile", "VS Code"),
    ("Enable reading pane on bottom inside Outlook view layout settings", "hidden_reading_pane", "Outlook"),
    ("Locate proxy PAC script configuration under Windows network proxy", "hidden_proxy_pac", "Windows Settings"),
    ("Configure auto-save interval to 30 seconds in advanced editor preferences", "hidden_autosave", "Microsoft Word"),
    ("Turn off streamer mode and overlay notifications in user settings", "hidden_streamer", "Discord"),
]

CONTRASTIVE_TARGETS = [
    ("Export PDF", ["File", "Edit", "View", "Share", "Help"], "Adobe Acrobat"),
    ("Preferences", ["Home", "Inbox", "Calendar", "Contacts"], "Outlook"),
    ("Billing", ["Dashboard", "Projects", "Team", "Docs"], "Notion"),
    ("Extensions", ["File", "Edit", "Selection", "View", "Run"], "VS Code"),
    ("Dark Mode", ["General", "Profile", "Notifications", "Billing"], "Slack"),
    ("Import CSV", ["Overview", "Charts", "Reports", "Help"], "Excel"),
    ("Archive", ["Compose", "Inbox", "Sent", "Drafts"], "Outlook"),
    ("Sign Out", ["Home", "Search", "Library", "Create"], "Spotify"),
    ("Reset Filters", ["Search", "Category", "Sort", "Apply"], "Chrome"),
    ("Add Account", ["Messages", "Calls", "Contacts", "Status"], "Discord"),
    ("Run Tests", ["Explorer", "Search", "Source Control", "Terminal"], "VS Code"),
    ("Format Document", ["File", "Edit", "View", "Help"], "VS Code"),
    ("Manage Storage", ["Drive", "Shared", "Recent", "Trash"], "Chrome"),
    ("Developer Tools", ["Back", "Forward", "Reload", "Bookmarks"], "Chrome"),
    ("Keyboard Shortcuts", ["File", "Insert", "Layout", "Review"], "Microsoft Word"),
    ("Check for Updates", ["Home", "Tools", "Window", "Help"], "Adobe Acrobat"),
    ("Publish", ["Design", "Prototype", "Inspect", "Assets"], "Figma"),
    ("Environment", ["Collections", "APIs", "Mock Servers", "Flows"], "Postman"),
    ("Breakout Rooms", ["Mute", "Stop Video", "Participants", "Chat"], "Zoom"),
    ("Audio Settings", ["Home", "Search", "Your Library", "Queue"], "Spotify"),
    ("Permissions", ["General", "Display", "Sound", "Notifications"], "Windows Settings"),
    ("Version History", ["Share", "Comments", "Updates", "Favorite"], "Notion"),
    ("Export SVG", ["Move", "Frame", "Pen", "Text"], "Figma"),
    ("Proxy", ["Params", "Authorization", "Headers", "Body"], "Postman"),
    ("Merge Cells", ["File", "Insert", "Page Layout", "Formulas"], "Excel"),
    ("Track Changes", ["Home", "Insert", "Draw", "Design"], "Microsoft Word"),
]

BOUNDARY_PAIRS = [
    ("Click Submit", "fast_vision", "boundary_submit"),
    ("Fill all required fields on the tax form and click Submit", "reasoning_planner", "boundary_submit_form"),
    ("Click the Settings gear icon", "fast_vision", "boundary_settings_icon"),
    ("Open Settings and figure out why sync is failing", "reasoning_planner", "boundary_settings_sync"),
    ("Click Delete on the highlighted row", "fast_vision", "boundary_delete_row"),
    ("Find every expired entry in the table and delete them", "reasoning_planner", "boundary_delete_expired"),
    ("Click the Export button", "fast_vision", "boundary_export_btn"),
    ("Export the report as CSV, open it in Excel, and remove empty columns", "reasoning_planner", "boundary_export_pipeline"),
    ("Type 'quarterly budget' in the search bar", "fast_vision", "boundary_search_type"),
    ("Search for the quarterly budget, find Q3 totals, and email them to finance", "reasoning_planner", "boundary_search_email"),
    ("Scroll down once to view more items", "fast_vision", "boundary_scroll_once"),
    ("Keep scrolling until you locate the hidden API token and copy it", "reasoning_planner", "boundary_scroll_until"),
    ("Click the Close button on the modal", "fast_vision", "boundary_close_modal"),
    ("Dismiss all popups, save unsaved changes if any, and exit the app", "reasoning_planner", "boundary_dismiss_save"),
    ("Press Ctrl+P to open print dialog", "fast_vision", "boundary_ctrl_p"),
    ("Print pages 3 to 7 in grayscale double-sided mode", "reasoning_planner", "boundary_print_cfg"),
    ("Click Download on the attachment card", "fast_vision", "boundary_dl_card"),
    ("Download all attachments from today's thread and sort them by sender", "reasoning_planner", "boundary_dl_thread"),
    ("Tap the Filter button", "fast_vision", "boundary_filter_btn"),
    ("Filter results by date, export the top 10, and share the link", "reasoning_planner", "boundary_filter_export"),
    ("Click Rename on the selected file", "fast_vision", "boundary_rename_one"),
    ("Rename all 15 files using snake_case matching their creation year", "reasoning_planner", "boundary_rename_all"),
    ("Click the Refresh icon", "fast_vision", "boundary_refresh_icon"),
    ("Refresh the dashboard every minute until the build turns green, then notify me", "reasoning_planner", "boundary_refresh_poll"),
]

FAILURE_STATUSES = ["not_visible", "no_screen_change", "click_missed", "element_obscured"]


def _normalize_group(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return cleaned[:64] or "empty"


def _format_user_prompt(
    instruction: str,
    rng: random.Random,
    *,
    force_state: bool = False,
    active_app: str | None = None,
    prev_status: str = "none",
    visible_ui_hints: list[str] | str | None = None,
) -> str:
    """Format either pure-instruction (50%) or state-aware (50%) prompt."""
    use_state = force_state or (rng.random() < 0.50)
    if not use_state:
        if rng.random() < 0.70:
            return instruction
        return f"instruction: {instruction}\nstate: unknown"

    app = active_app or rng.choice(DESKTOP_APPS)
    if isinstance(visible_ui_hints, list):
        hints_str = ", ".join(visible_ui_hints)
    elif isinstance(visible_ui_hints, str):
        hints_str = visible_ui_hints
    else:
        hints_str = "unknown"

    return (
        f"instruction: {instruction}\n"
        f"active_app: {app}\n"
        f"prev_status: {prev_status}\n"
        f"visible_ui_hints: {hints_str}"
    )


def _make_row(
    idx: int,
    category: str,
    group_key: str,
    user_text: str,
    label: str,
) -> dict:
    return {
        "id": f"zb_{idx:05d}",
        "category": category,
        "group_key": group_key,
        "label": label,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": label},
        ],
    }


def build_raw_candidates(seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    candidates: list[dict] = []
    idx = 0

    # 1. Atomic visible clicks (fast_vision)
    for target, kind in ATOMIC_CLICK_TARGETS:
        for phrase in CLICK_PHRASES:
            instr = phrase.format(target=target, kind=kind)
            distractors = rng.sample(
                [t for t, _ in ATOMIC_CLICK_TARGETS if t != target], k=4
            )
            hints = distractors + [target]
            rng.shuffle(hints)
            user_text = _format_user_prompt(
                instr,
                rng,
                prev_status="none",
                visible_ui_hints=hints if rng.random() < 0.70 else "unknown",
            )
            idx += 1
            candidates.append(
                _make_row(
                    idx,
                    "atomic_visible",
                    f"click_{_normalize_group(target)}",
                    user_text,
                    "fast_vision",
                )
            )

    # 2. Typing & simple single-step GUI actions (fast_vision)
    for text_val, field, app in TYPE_INPUTS:
        for phrase in TYPE_PHRASES:
            instr = phrase.format(text=text_val, field=field)
            user_text = _format_user_prompt(
                instr, rng, active_app=app, prev_status="none"
            )
            idx += 1
            candidates.append(
                _make_row(
                    idx,
                    "atomic_type",
                    f"type_{_normalize_group(field)}_{_normalize_group(text_val)}",
                    user_text,
                    "fast_vision",
                )
            )

    for instr, gkey, app in SIMPLE_NON_CLICK_ACTIONS:
        for rep in range(6):
            user_text = _format_user_prompt(
                instr,
                rng,
                force_state=(rep % 2 == 1),
                active_app=app,
                prev_status="none",
            )
            idx += 1
            candidates.append(
                _make_row(idx, "atomic_action", gkey, user_text, "fast_vision")
            )

    # 3. Multi-step & planning tasks (reasoning_planner)
    for task, app in MULTI_STEP_TASKS:
        lower_task = task[0].lower() + task[1:]
        for var in MULTI_STEP_VARIATIONS:
            instr = var.format(task=task, lower_task=lower_task)
            user_text = _format_user_prompt(
                instr, rng, active_app=app, prev_status="none"
            )
            idx += 1
            candidates.append(
                _make_row(
                    idx,
                    "multi_step",
                    f"ms_{_normalize_group(task[:44])}",
                    user_text,
                    "reasoning_planner",
                )
            )

    # 4. Hidden / nested menu tasks (reasoning_planner)
    for task, gkey, app in HIDDEN_MENU_TASKS:
        prefixes = ["", "Please ", "Go to settings and ", "Find where to ", "Locate and "]
        for pref in prefixes:
            instr = (pref + task[0].lower() + task[1:]) if pref else task
            user_text = _format_user_prompt(
                instr,
                rng,
                active_app=app,
                prev_status="none",
                visible_ui_hints=["File", "Edit", "View", "Help"]
                if rng.random() < 0.40
                else "unknown",
            )
            idx += 1
            candidates.append(
                _make_row(idx, "hidden_nested", gkey, user_text, "reasoning_planner")
            )

    # 5. Escalation on prev_status failure (reasoning_planner)
    for target, kind in ATOMIC_CLICK_TARGETS:
        for status in FAILURE_STATUSES:
            phrase = rng.choice(CLICK_PHRASES)
            instr = phrase.format(target=target, kind=kind)
            distractors = rng.sample(
                [t for t, _ in ATOMIC_CLICK_TARGETS if t != target], k=4
            )
            user_text = _format_user_prompt(
                instr,
                rng,
                force_state=True,
                prev_status=status,
                visible_ui_hints=distractors if rng.random() < 0.65 else "unknown",
            )
            idx += 1
            candidates.append(
                _make_row(
                    idx,
                    "failure_escalation",
                    f"fail_{_normalize_group(target)}_{status}",
                    user_text,
                    "reasoning_planner",
                )
            )

    # 6. Contrastive visible_ui_hints pairs
    for target, non_matching_hints, app in CONTRASTIVE_TARGETS:
        for phrase in CLICK_PHRASES[:5]:
            instr = phrase.format(target=target, kind="button")

            pos_hints = list(non_matching_hints) + [target]
            rng.shuffle(pos_hints)
            pos_text = _format_user_prompt(
                instr,
                rng,
                force_state=True,
                active_app=app,
                prev_status="none",
                visible_ui_hints=pos_hints,
            )
            idx += 1
            candidates.append(
                _make_row(
                    idx,
                    "contrastive_hints_present",
                    f"ch_{_normalize_group(target)}",
                    pos_text,
                    "fast_vision",
                )
            )

            neg_text = _format_user_prompt(
                instr,
                rng,
                force_state=True,
                active_app=app,
                prev_status="none",
                visible_ui_hints=non_matching_hints,
            )
            idx += 1
            candidates.append(
                _make_row(
                    idx,
                    "contrastive_hints_missing",
                    f"ch_{_normalize_group(target)}",
                    neg_text,
                    "reasoning_planner",
                )
            )

    # 7. Hard boundary pairs
    for instr, label, gkey in BOUNDARY_PAIRS:
        for rep in range(4):
            user_text = _format_user_prompt(
                instr,
                rng,
                force_state=(rep % 2 == 1),
                prev_status="none",
            )
            idx += 1
            candidates.append(_make_row(idx, "boundary", gkey, user_text, label))

    return candidates


def deduplicate_candidates(rows: list[dict]) -> list[dict]:
    """Deduplicate by exact user message content (ensuring consistent labels)."""
    seen_prompt: set[str] = set()
    unique_rows: list[dict] = []
    for row in rows:
        user_msg = row["messages"][1]["content"].strip()
        key = hashlib.sha256(user_msg.encode("utf-8")).hexdigest()
        if key in seen_prompt:
            continue
        seen_prompt.add(key)
        unique_rows.append(row)
    return unique_rows


def split_stratified_by_group(
    rows: list[dict],
    seed: int = SEED,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split groups per category into train/val/test without group leakage."""
    rng = random.Random(seed)

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["group_key"]].append(r)

    cat_groups: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    for gkey, grp_rows in groups.items():
        dom_cat = Counter(r["category"] for r in grp_rows).most_common(1)[0][0]
        cat_groups[dom_cat].append((gkey, grp_rows))

    split_buckets: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for dom_cat in sorted(cat_groups.keys()):
        items = cat_groups[dom_cat]
        rng.shuffle(items)
        n = len(items)
        if n >= 10:
            n_val = max(1, round(n * val_ratio))
            n_test = max(1, round(n * (1.0 - train_ratio - val_ratio)))
            n_train = max(1, n - n_val - n_test)
        elif n >= 3:
            n_val = 1
            n_test = 1
            n_train = n - 2
        else:
            n_train, n_val, n_test = n, 0, 0

        for _, grp_rows in items[:n_train]:
            split_buckets["train"].extend(grp_rows)
        for _, grp_rows in items[n_train : n_train + n_val]:
            split_buckets["val"].extend(grp_rows)
        for _, grp_rows in items[n_train + n_val :]:
            split_buckets["test"].extend(grp_rows)

    balanced: dict[str, list[dict]] = {}
    for split_name, bucket in split_buckets.items():
        by_label: dict[str, list[dict]] = defaultdict(list)
        for r in bucket:
            by_label[r["label"]].append(r)
        min_count = min(len(v) for v in by_label.values())
        max_allowed = int(min_count * 1.04) + 1
        out = []
        for _, items in by_label.items():
            rng.shuffle(items)
            out.extend(items[:max_allowed])
        rng.shuffle(out)
        for i, r in enumerate(out, start=1):
            r["id"] = f"{split_name}_{i:05d}"
        balanced[split_name] = out

    return balanced["train"], balanced["val"], balanced["test"]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "data"

    raw = build_raw_candidates(SEED)
    deduped = deduplicate_candidates(raw)
    train, val, test = split_stratified_by_group(deduped, SEED)

    write_jsonl(data_dir / "train.jsonl", train)
    write_jsonl(data_dir / "val.jsonl", val)
    write_jsonl(data_dir / "test.jsonl", test)

    for name, split in [("train", train), ("val", val), ("test", test)]:
        counts = Counter(r["label"] for r in split)
        cats = Counter(r["category"] for r in split)
        print(f"[{name}] total={len(split)} labels={dict(counts)} categories={dict(cats)}")


if __name__ == "__main__":
    main()
