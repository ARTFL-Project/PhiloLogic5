import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { mount, flushPromises } from "@vue/test-utils";
import { nextTick } from "vue";
import { createGlobalConfig, createMockHttp } from "./helpers.js";
import { useMainStore } from "../src/stores/main.js";
import webConfig from "./fixtures/web_config.json";
import SearchForm from "../src/components/SearchForm.vue";

function mountSearchForm(overrides = {}) {
    const global = createGlobalConfig({
        philoConfig: { ...webConfig, ...overrides.philoConfig },
        route: { name: "concordance", path: "/concordance", query: { report: "concordance" } },
        stubs: {
            MetadataFields: { template: "<div class='metadata-fields-stub' />" },
            SearchTips: { template: "<div class='search-tips-stub' />" },
            ProgressSpinner: { template: "<div class='spinner-stub' />" },
        },
        ...overrides,
    });

    const store = useMainStore();
    store.formData = {
        ...store.formData,
        report: "concordance",
        q: "",
        results_per_page: 25,
    };
    store.reportValues = {
        concordance: new Set(["q", "method", "cooc_order", "method_arg", "results_per_page", "sort_by", "start", "end", ...webConfig.metadata]),
        kwic: new Set(["q", "method", "cooc_order", "method_arg", "results_per_page", ...webConfig.metadata]),
        collocation: new Set(["q", "colloc_filter_choice", "colloc_within", "filter_frequency", "filter_df_pct", ...webConfig.metadata]),
        time_series: new Set(["q", "method", "cooc_order", "method_arg", "start_date", "end_date", "year_interval", ...webConfig.metadata]),
        aggregation: new Set(["q", "method", "cooc_order", "method_arg", "group_by", ...webConfig.metadata]),
    };

    return mount(SearchForm, { global, attachTo: overrides.attachTo });
}

describe("SearchForm", () => {
    // --- Rendering ---
    it("renders search form with query input", () => {
        const wrapper = mountSearchForm();
        expect(wrapper.find("#query-term-input").exists()).toBe(true);
    });

    it("renders report type buttons", () => {
        const wrapper = mountSearchForm();
        const buttons = wrapper.findAll("#report .btn");
        expect(buttons.length).toBe(webConfig.search_reports.length);
    });

    it("renders search button", () => {
        const wrapper = mountSearchForm();
        expect(wrapper.find("#button-search").exists()).toBe(true);
    });

    it("renders reset button", () => {
        const wrapper = mountSearchForm();
        expect(wrapper.find("#reset_form").exists()).toBe(true);
    });

    it("renders toggle form button", () => {
        const wrapper = mountSearchForm();
        expect(wrapper.find("#show-search-form").exists()).toBe(true);
    });

    // --- @click="reportChange(searchReport)" ---
    it("changes report type on button click", async () => {
        const wrapper = mountSearchForm();
        const store = useMainStore();
        const buttons = wrapper.findAll("#report .btn");
        // Click on the second report type
        await buttons[1].trigger("click");
        await nextTick();
        expect(store.currentReport).toBe(webConfig.search_reports[1]);
    });

    // --- @change on mobile dropdown ---
    it("changes report type on mobile dropdown change", async () => {
        const wrapper = mountSearchForm();
        const select = wrapper.find("#report-type-mobile-select");
        await select.setValue("kwic");
        await nextTick();
        const store = useMainStore();
        expect(store.currentReport).toBe("kwic");
    });

    // --- @click="onSubmit()" ---
    it("submits search on search button click", async () => {
        const wrapper = mountSearchForm();
        await wrapper.find("#query-term-input").setValue("liberty");
        await wrapper.find("#button-search").trigger("click");
        await nextTick();
        // Should attempt to navigate via router
    });

    // --- @keyup.enter="onSubmit()" on form ---
    it("submits search on Enter key in form", async () => {
        const wrapper = mountSearchForm();
        await wrapper.find("#query-term-input").setValue("liberty");
        await wrapper.find("form").trigger("keyup.enter");
        await nextTick();
    });

    // --- @reset="onReset" ---
    it("clears form on reset", async () => {
        const wrapper = mountSearchForm();
        await wrapper.find("#query-term-input").setValue("liberty");
        await wrapper.find("form").trigger("reset");
        await nextTick();
        expect(wrapper.find("#query-term-input").element.value).toBe("");
    });

    // --- @click="toggleForm()" ---
    it("toggles advanced search options visibility", async () => {
        const wrapper = mountSearchForm();
        const toggleBtn = wrapper.find("#show-search-form");

        expect(wrapper.find("#search-elements").exists()).toBe(false);
        await toggleBtn.trigger("click");
        await nextTick();
        expect(wrapper.find("#search-elements").exists()).toBe(true);
    });

    it("hides advanced options on second toggle click", async () => {
        const wrapper = mountSearchForm();
        const toggleBtn = wrapper.find("#show-search-form");

        await toggleBtn.trigger("click");
        await nextTick();
        expect(wrapper.find("#search-elements").exists()).toBe(true);

        await toggleBtn.trigger("click");
        await nextTick();
        expect(wrapper.find("#search-elements").exists()).toBe(false);
    });

    // --- @mouseover/@mouseleave on tips button ---
    it("shows tips label on hover", async () => {
        const wrapper = mountSearchForm();
        const tipsBtn = wrapper.find(".btn-outline-info");
        // Pre-hover: button shows "?" placeholder, not the localized tips text
        expect(tipsBtn.text()).toContain("?");

        await tipsBtn.trigger("mouseover");
        await nextTick();
        expect(tipsBtn.text()).not.toContain("?");

        await tipsBtn.trigger("mouseleave");
        await nextTick();
        expect(tipsBtn.text()).toContain("?");
    });

    // --- @input="onChange('q')" autocomplete ---
    it("triggers autocomplete on query input", async () => {
        const http = createMockHttp({ "autocomplete.py": [] });
        const wrapper = mountSearchForm({ http });
        const input = wrapper.find("#query-term-input");
        await input.setValue("lib");
        await input.trigger("input");
        await nextTick();
        // Should have called autocomplete endpoint
    });

    // --- the input as a combobox: what a screen reader reads as the suggestions are arrowed through ---
    it("makes the suggestion highlighted the input's active descendant", async () => {
        vi.useFakeTimers();
        const http = createMockHttp({
            "autocomplete_term.py": ['<span class="highlight">giov</span>a', '<span class="highlight">giov</span>acchimo'],
        });
        const wrapper = mountSearchForm({ http, attachTo: document.body });
        const input = wrapper.find("#query-term-input");
        expect(input.attributes("role")).toBe("combobox");
        expect(input.attributes("aria-controls")).toBe("autocomplete-q");
        expect(input.attributes("aria-expanded")).toBe("false");
        input.element.focus();
        await input.setValue("giov");
        vi.advanceTimersByTime(200);
        await flushPromises();
        vi.useRealTimers();
        expect(input.attributes("aria-expanded")).toBe("true");
        expect(input.attributes("aria-activedescendant")).toBeUndefined();
        await input.trigger("keyup.down");
        await input.trigger("keyup.down");
        const active = input.attributes("aria-activedescendant");
        expect(active).toBe("autocomplete-q-1");
        expect(document.getElementById(active).textContent).toBe("giovacchimo");
        expect(document.getElementById(active).getAttribute("aria-selected")).toBe("true");
        await input.trigger("keyup.escape");
        expect(input.attributes("aria-expanded")).toBe("false");
        expect(input.attributes("aria-activedescendant")).toBeUndefined();
        wrapper.unmount();
    });

    // --- @keyup.escape="clearAutoCompletePopup" ---
    it("clears autocomplete on Escape key", async () => {
        const wrapper = mountSearchForm();
        const input = wrapper.find("#query-term-input");
        await input.trigger("keyup.escape");
        await nextTick();
        // The autocomplete <ul> is rendered v-if results.length > 0 — it should not be present
        expect(wrapper.find("#autocomplete-q").exists()).toBe(false);
    });

    // --- @change="toggleApproximate" ---
    it("toggles approximate match in advanced options", async () => {
        const wrapper = mountSearchForm();
        // Open advanced options first
        await wrapper.find("#show-search-form").trigger("click");
        await nextTick();

        const checkbox = wrapper.find("#approximate-input");
        await checkbox.trigger("change");
        await nextTick();
    });

    it("searches for words with one letter different, or two if chosen", async () => {
        const wrapper = mountSearchForm();
        const store = useMainStore();
        await wrapper.find("#show-search-form").trigger("click");
        const menu = wrapper.find("#approximate-letters");
        expect(menu.element.value).toBe("1"); // what checking the box will do

        await wrapper.find("#approximate-input").trigger("change");
        expect(menu.findAll("option").map((option) => option.element.value)).toEqual(["1", "2"]);
        expect(store.formData).toMatchObject({ approximate: "yes", approximate_letters: "1", approximate_ratio: "" });

        await menu.setValue("2");
        expect(store.formData).toMatchObject({ approximate: "yes", approximate_letters: "2", approximate_ratio: "" });

        await wrapper.find("#approximate-input").trigger("change");
        expect(store.formData).toMatchObject({ approximate: "no", approximate_letters: "", approximate_ratio: "" });
    });

    it("keeps the similarity of an old link until another choice is made", async () => {
        const wrapper = mountSearchForm();
        const store = useMainStore();
        store.updateFormData({ ...store.formData, approximate: "yes", approximate_ratio: "80" });
        await wrapper.find("#show-search-form").trigger("click");
        const menu = wrapper.find("#approximate-letters");
        expect(menu.element.selectedOptions[0].textContent).toContain("80%");
        expect(store.formData).toMatchObject({ approximate_letters: "", approximate_ratio: "80" });

        await menu.setValue("1");
        expect(store.formData).toMatchObject({ approximate: "yes", approximate_letters: "1", approximate_ratio: "" });
        expect(menu.findAll("option").length).toBe(2);
    });

    // --- @change="toggleCoocOrder" ---
    it("toggles co-occurrence order in advanced options", async () => {
        const wrapper = mountSearchForm();
        await wrapper.find("#show-search-form").trigger("click");
        await nextTick();

        const checkbox = wrapper.find("#co-occurrence-order-input");
        if (checkbox.exists()) {
            await checkbox.trigger("change");
            await nextTick();
        }
    });

    // --- Collocation params shown when report is collocation ---
    it("shows collocation params when collocation report selected", async () => {
        const wrapper = mountSearchForm();
        const store = useMainStore();
        store.currentReport = "collocation";
        await wrapper.find("#show-search-form").trigger("click");
        await nextTick();
        expect(wrapper.find("#collocation-params").exists()).toBe(true);
    });

    it("sets the share of sentences above which collocate words are filtered, with a slider read out in full", async () => {
        const wrapper = mountSearchForm();
        const store = useMainStore();
        store.currentReport = "collocation";
        await wrapper.find("#show-search-form").trigger("click");
        await nextTick();
        const common = wrapper.findAll(".dropdown-item").find((item) => item.text() === "common words");
        await common.trigger("click");
        await nextTick();
        const slider = wrapper.find("#filter-df-pct");
        expect(slider.exists()).toBe(true);
        expect(slider.attributes("min")).toBe("0.5");
        expect(slider.attributes("max")).toBe("5");
        expect(slider.element.value).toBe("1");
        expect(slider.attributes("aria-valuetext")).toBe("Drop words appearing in more than 1 percent of sentences");
        await slider.setValue("2.5");
        expect(store.formData.filter_df_pct).toBe("2.5");
        expect(wrapper.find("#filter-df-pct").attributes("aria-valuetext")).toContain("2.5 percent");
    });

    // --- Time series params shown when report is time_series ---
    it("shows time series params when time_series report selected", async () => {
        const wrapper = mountSearchForm();
        const store = useMainStore();
        store.currentReport = "time_series";
        await wrapper.find("#show-search-form").trigger("click");
        await nextTick();
        expect(wrapper.find("#time-series-params").exists()).toBe(true);
    });
});

describe("SearchForm options panel and keyboard focus", () => {
    let outside;
    async function openPanel() {
        const wrapper = mountSearchForm({ attachTo: document.body });
        await wrapper.find("#show-search-form").trigger("click");
        await nextTick();
        expect(wrapper.find("#search-elements").exists()).toBe(true);
        return wrapper;
    }
    function focusOut(el, relatedTarget) {
        el.dispatchEvent(new FocusEvent("focusout", { bubbles: true, relatedTarget }));
        return nextTick();
    }
    beforeEach(() => {
        outside = document.createElement("button");
        document.body.appendChild(outside);
    });
    afterEach(() => outside.remove());

    it("closes the options when focus moves to an element outside the component", async () => {
        const wrapper = await openPanel();
        await focusOut(wrapper.find("#approximate-input").element, outside);
        expect(wrapper.find("#search-elements").exists()).toBe(false);
        wrapper.unmount();
    });

    it("keeps the options open when focus goes nowhere (click on blank space, window blur)", async () => {
        const wrapper = await openPanel();
        const errors = vi.spyOn(console, "error").mockImplementation(() => {});
        const warns = vi.spyOn(console, "warn").mockImplementation(() => {});
        await focusOut(wrapper.find("#approximate-input").element, null);
        expect([...errors.mock.calls, ...warns.mock.calls].filter(c => /Unhandled|TypeError/.test(String(c[0]) + String(c[1])))).toEqual([]);
        errors.mockRestore();
        warns.mockRestore();
        expect(wrapper.find("#search-elements").exists()).toBe(true);
        wrapper.unmount();
    });

    it("keeps the options open when focus moves to another control, or to the tips dialog, inside the component", async () => {
        const wrapper = await openPanel();
        await focusOut(wrapper.find("#approximate-input").element, wrapper.find("#query-term-input").element);
        expect(wrapper.find("#search-elements").exists()).toBe(true);
        const tips = wrapper.find("#search-tips");
        expect(wrapper.find("form").element.contains(tips.element)).toBe(false);
        await focusOut(wrapper.find("#approximate-input").element, tips.element);
        expect(wrapper.find("#search-elements").exists()).toBe(true);
        wrapper.unmount();
    });

    it("keeps the options open when focus moves to an element enclosing the component (a click on its padding)", async () => {
        const nav = document.createElement("nav");
        nav.tabIndex = -1;
        document.body.appendChild(nav);
        const wrapper = mountSearchForm({ attachTo: nav });
        await wrapper.find("#show-search-form").trigger("click");
        await nextTick();
        await focusOut(wrapper.find("#approximate-input").element, nav);
        expect(wrapper.find("#search-elements").exists()).toBe(true);
        wrapper.unmount();
        nav.remove();
    });

    it("closes the options on Escape from inside them, and gives the toggle button the focus", async () => {
        const wrapper = await openPanel();
        const field = wrapper.find("#approximate-input");
        field.element.focus();
        await field.trigger("keydown", { key: "Escape" });
        expect(wrapper.find("#search-elements").exists()).toBe(false);
        expect(document.activeElement.id).toBe("show-search-form");
        wrapper.unmount();
    });

    it("closes the options on Escape from the query input, without moving the focus", async () => {
        const wrapper = await openPanel();
        const input = wrapper.find("#query-term-input");
        input.element.focus();
        await input.trigger("keydown", { key: "Escape" });
        expect(wrapper.find("#search-elements").exists()).toBe(false);
        expect(document.activeElement.id).toBe("query-term-input");
        wrapper.unmount();
    });

    it("leaves the options open on the Escape that closes a suggestion list, and closes them on the next", async () => {
        vi.useFakeTimers();
        const http = createMockHttp({ "autocomplete_term.py": ["giova", "giovacchimo"] });
        const wrapper = mountSearchForm({ http, attachTo: document.body });
        await wrapper.find("#show-search-form").trigger("click");
        const input = wrapper.find("#query-term-input");
        input.element.focus();
        await input.setValue("giov");
        vi.advanceTimersByTime(200);
        await flushPromises();
        vi.useRealTimers();
        expect(input.attributes("aria-expanded")).toBe("true");
        await input.trigger("keydown", { key: "Escape" });
        await input.trigger("keyup", { key: "Escape" });
        expect(input.attributes("aria-expanded")).toBe("false");
        expect(wrapper.find("#search-elements").exists()).toBe(true);
        await input.trigger("keydown", { key: "Escape" });
        expect(wrapper.find("#search-elements").exists()).toBe(false);
        wrapper.unmount();
    });
});
