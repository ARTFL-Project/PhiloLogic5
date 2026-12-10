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
        collocation: new Set(["q", "colloc_filter_choice", "colloc_within", "filter_frequency", ...webConfig.metadata]),
        time_series: new Set(["q", "method", "cooc_order", "method_arg", "start_date", "end_date", "year_interval", ...webConfig.metadata]),
        aggregation: new Set(["q", "method", "cooc_order", "method_arg", "group_by", ...webConfig.metadata]),
    };

    return mount(SearchForm, { global, ...overrides.mountOptions });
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
    it("changes report type on button click, the report shown staying until the search runs", async () => {
        const wrapper = mountSearchForm();
        const store = useMainStore();
        const buttons = wrapper.findAll("#report .btn");
        // Click on the second report type
        await buttons[1].trigger("click");
        await nextTick();
        expect(buttons[1].attributes("aria-pressed")).toBe("true");
        expect(store.currentReport).toBe("concordance");
        expect(store.formData.report).toBe("concordance");
    });

    // --- @change on mobile dropdown ---
    it("changes report type on mobile dropdown change", async () => {
        const wrapper = mountSearchForm();
        const select = wrapper.find("#report-type-mobile-select");
        await select.setValue("kwic");
        await nextTick();
        expect(wrapper.find("#kwic").attributes("aria-pressed")).toBe("true");
        expect(useMainStore().currentReport).toBe("concordance");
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

    // --- @keyup.escape="clearAutoCompletePopup" ---
    it("clears autocomplete on Escape key", async () => {
        const wrapper = mountSearchForm();
        const input = wrapper.find("#query-term-input");
        await input.trigger("keyup.escape");
        await nextTick();
        // The autocomplete <ul> is rendered v-if results.length > 0 — it should not be present
        expect(wrapper.find("#autocomplete-q").exists()).toBe(false);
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

describe("SearchForm and the search shown", () => {
    const methodSelect = (wrapper) => wrapper.findAll("select").find((s) => s.find("option[value='exact_cooc']").exists());

    // What the form is set to, its options open: another report, co-occurrence method and order
    async function edited() {
        const wrapper = mountSearchForm();
        await flushPromises();
        await wrapper.find("#query-term-input").setValue("liberty");
        await wrapper.findAll("#report .btn")[1].trigger("click"); // KWIC, which opens the options
        await nextTick();
        await methodSelect(wrapper).setValue("sentence");
        await wrapper.find("#co-occurrence-order-input").trigger("change");
        await nextTick();
        return wrapper;
    }

    it("leaves the search shown as it is until the form's runs", async () => {
        const wrapper = await edited();
        const store = useMainStore();
        expect(store.formData).toMatchObject({ report: "concordance", method: "proxy", cooc_order: "yes" });
        expect(store.currentReport).toBe("concordance");

        await wrapper.find("form").trigger("submit");
        await flushPromises();
        const route = wrapper.vm.$router.currentRoute.value;
        expect(route.path).toBe("/kwic");
        expect(route.query).toMatchObject({ q: "liberty", method: "sentence", cooc_order: "no" });
    });

    it("clears the form, not the search shown", async () => {
        const wrapper = await edited();
        const store = useMainStore();
        store.defaultFields = { ...store.formData, method: "proxy", cooc_order: "yes" }; // as initFromConfig gives them
        store.formData.method = "exact_cooc"; // a search shown with values other than the defaults
        await nextTick();
        await wrapper.find("form").trigger("reset");
        await nextTick();
        expect(methodSelect(wrapper).element.value).toBe("proxy");
        expect(store.formData.method).toBe("exact_cooc");
    });

    it("shows the search shown again when the URL changes, and what the page sets in it", async () => {
        const wrapper = await edited();
        const store = useMainStore();
        store.formData = { ...store.formData, method: "exact_cooc", method_arg: "3" }; // as App sets it from the URL
        await wrapper.vm.$router.push("/concordance?q=liberty&method=exact_cooc&method_arg=3");
        await flushPromises();
        expect(methodSelect(wrapper).element.value).toBe("exact_cooc");
        expect(wrapper.find("#method-arg").element.value).toBe("3");
        expect(wrapper.find("#co-occurrence-order-input").element.checked).toBe(true);

        store.formData.method_arg = "4"; // the page settling on a value of the search shown
        await nextTick();
        expect(wrapper.find("#method-arg").element.value).toBe("4");
    });
});

describe("SearchForm autocomplete", () => {
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    const suggestions = ['<span class="highlight">lib</span>re', '<span class="highlight">lib</span>erté'];

    async function typeTerms(value) {
        const http = createMockHttp({ "autocomplete_term.py": suggestions });
        const wrapper = mountSearchForm({ http, mountOptions: { attachTo: document.body } });
        const input = wrapper.find("#query-term-input");
        input.element.focus();
        await input.setValue(value);
        await vi.advanceTimersByTimeAsync(200);
        await flushPromises();
        return { wrapper, input };
    }

    it("lists the suggestions as options to add, the field a combobox describing its keys", async () => {
        const { wrapper, input } = await typeTerms("lib");
        const list = wrapper.find("#autocomplete-q");
        expect(list.attributes("role")).toBe("listbox");
        expect(list.attributes("aria-multiselectable")).toBe("true");
        const options = list.findAll("[role=option]");
        expect(options.map((o) => o.text())).toEqual(["libre", "liberté"]);
        expect(options.map((o) => o.attributes("aria-selected"))).toEqual(["false", "false"]);
        expect(input.attributes()).toMatchObject({
            role: "combobox", "aria-autocomplete": "list", "aria-expanded": "true", "aria-controls": "autocomplete-q",
        });
        const instructions = wrapper.find(`#${input.attributes("aria-describedby")}`);
        expect(instructions.text()).toContain("Space to add or remove");
        expect(wrapper.find("[role=status]").text()).toBe("2 suggestions for lib");
        wrapper.unmount();
    });

    it("adds a suggestion clicked, OR the ones before, and stays open", async () => {
        const { wrapper, input } = await typeTerms("amour lib");
        const options = () => wrapper.findAll("#autocomplete-q [role=option]");
        await options()[1].trigger("click");
        expect(input.element.value).toBe('amour "liberté"');
        await options()[0].trigger("click");
        expect(input.element.value).toBe('amour "libre" | "liberté"');
        expect(options().map((o) => o.attributes("aria-selected"))).toEqual(["true", "true"]);
        // a click keeps the focus in the field, whose blur closes the list
        const press = new MouseEvent("mousedown", { bubbles: true, cancelable: true });
        options()[0].element.dispatchEvent(press);
        expect(press.defaultPrevented).toBe(true);
        wrapper.unmount();
    });

    it("is used with the keys: arrows to move, Space to add, Enter to add and close", async () => {
        const { wrapper, input } = await typeTerms("lib");
        await input.trigger("keydown", { key: "ArrowDown" });
        expect(input.attributes("aria-activedescendant")).toBe("autocomplete-q-option-0");
        expect(wrapper.find("#autocomplete-q-option-0").classes()).toContain("is-active");
        await input.trigger("keydown", { key: " " });
        expect(input.element.value).toBe('"libre"');
        await input.trigger("keydown", { key: "ArrowDown" });
        await input.trigger("keydown", { key: "Enter" });
        expect(input.element.value).toBe('"libre" | "liberté"');
        expect(wrapper.find("#autocomplete-q").exists()).toBe(false);
        expect(input.attributes("aria-expanded")).toBe("false");
        expect(input.attributes("aria-activedescendant")).toBeUndefined();
        wrapper.unmount();
    });

    it("closes the list when the field is left", async () => {
        const { wrapper, input } = await typeTerms("lib");
        await input.trigger("blur");
        expect(wrapper.find("#autocomplete-q").exists()).toBe(false);
        expect(wrapper.find("[role=status]").text()).toBe("");
        wrapper.unmount();
    });
});

describe("SearchForm options panel and keyboard focus", () => {
    let outside;
    async function openPanel() {
        const wrapper = mountSearchForm({ mountOptions: { attachTo: document.body } });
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
        const wrapper = mountSearchForm({ mountOptions: { attachTo: nav } });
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
        const wrapper = mountSearchForm({ http, mountOptions: { attachTo: document.body } });
        await wrapper.find("#show-search-form").trigger("click");
        const input = wrapper.find("#query-term-input");
        input.element.focus();
        await input.setValue("giov");
        vi.advanceTimersByTime(200);
        await flushPromises();
        vi.useRealTimers();
        expect(input.attributes("aria-expanded")).toBe("true");
        await input.trigger("keydown", { key: "Escape" });
        expect(input.attributes("aria-expanded")).toBe("false");
        expect(wrapper.find("#search-elements").exists()).toBe(true);
        await input.trigger("keydown", { key: "Escape" });
        expect(wrapper.find("#search-elements").exists()).toBe(false);
        wrapper.unmount();
    });
});
