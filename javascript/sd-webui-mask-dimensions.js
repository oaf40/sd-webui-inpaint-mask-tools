// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2025-2026 oaf40

let imt_uiInitialized = false;

function imt_getActiveTab(containerSelector) {
	const uiContainer = gradioApp().querySelector(containerSelector);
	if (!uiContainer) return null;

	return uiContainer.querySelector(
		'div.tab-nav button.selected, [role="tab"][aria-selected="true"]',
	);
}

function imt_isInInpaintMode() {
	const uiActiveTab = imt_getActiveTab("#tabs");
	const uiActiveImg2ImgTab = imt_getActiveTab("#mode_img2img");

	return (
		uiActiveTab?.textContent.trim().toLowerCase() === "img2img" &&
		uiActiveImg2ImgTab?.textContent.trim().toLowerCase() === "inpaint"
	);
}

function imt_updateQuickControls() {
	const uiQuickControls = gradioApp().querySelectorAll(
		"div.imt_quickcontrols button",
	);
	const inpaintModeActive = imt_isInInpaintMode();
	for (const uiButton of uiQuickControls)
		uiButton.disabled = !inpaintModeActive;
}

function imt_onImg2ImgTabChanged(mutationsList) {
	for (const mut of mutationsList) {
		if (
			(mut.type === "childList" &&
				mut.target.tagName.toLowerCase() === "button") ||
			(mut.type === "attributes" &&
				mut.target.matches('div.tab-nav button, [role="tab"]'))
		) {
			imt_updateQuickControls();
			// ignore all the following mutations, run just once
			return;
		}
	}
}

function imt_setupUi() {
	if (imt_uiInitialized) return;

	const uiDimensionsRow = gradioApp().getElementById("img2img_dimensions_row");
	if (!uiDimensionsRow) return;

	imt_uiInitialized = true;

	// Reapply quick controls labels because Gradio doesn't allow setting arbitrary
	// HTML tags as values from Python without creating a custom control.
	new Map([
		["img2img_imt_calc_blur_pad_round", "🎭<sup>BP</sup>"],
		["img2img_imt_calc_raw", "🎭<sup>RAW</sup>"],
	]).forEach((v, k) => {
		const uiButton = gradioApp().getElementById(k);
		if (uiButton) uiButton.innerHTML = v;
	});
	// Move quick controls to the "Resize to" tab. There should be a way to do it
	// in Python tho..?
	const uiTargetParent = uiDimensionsRow.parentNode;
	for (const dom of gradioApp().querySelectorAll(".imt_quickcontrols")) {
		uiTargetParent.appendChild(dom);
	}
	imt_updateQuickControls();

	// Quick controls are meant to be used only in the Inpaint mode, try to hide
	// them when the Inpaint tab becomes inactive.
	const uiTabsContainer = gradioApp().querySelector("#tabs");
	const uiImg2ImgTabsContainer = gradioApp().querySelector("#mode_img2img");
	const tabObserver = new MutationObserver(imt_onImg2ImgTabChanged);
	const observerConf = {
		childList: true,
		subtree: true,
		attributes: true,
		attributeFilter: ["class", "aria-selected"],
	};
	if (uiTabsContainer) tabObserver.observe(uiTabsContainer, observerConf);
	if (uiImg2ImgTabsContainer)
		tabObserver.observe(uiImg2ImgTabsContainer, observerConf);
}

function imt_waitForUi() {
	if (imt_uiInitialized) return;

	if (gradioApp().getElementById("img2img_dimensions_row")) {
		imt_setupUi(); // Gradio 3 and 4 work straight away
		return;
	}

	// Gradio 6 mounts inactive tabs lazily. Wait for the img2img tab content
	// to be inserted into the DOM before running the one-time setup.
	const uiTabsContainer = gradioApp().querySelector("#tabs");
	if (!uiTabsContainer) return;

	const bootstrapObserver = new MutationObserver(() => {
		if (!gradioApp().getElementById("img2img_dimensions_row")) return;
		bootstrapObserver.disconnect();
		imt_setupUi();
	});
	bootstrapObserver.observe(uiTabsContainer, {
		childList: true,
		subtree: true,
	});
}

onUiLoaded(imt_waitForUi);
