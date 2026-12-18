import { describe, it, expect, vi } from "vitest";
import { mount, flushPromises } from "@vue/test-utils";
import { nextTick } from "vue";
import { createTestPinia, createTestI18n, createTestConfig, createTestRouter, createMockHttp } from "./helpers.js";
import { useMainStore } from "../src/stores/main.js";
import SearchArguments from "../src/components/SearchArguments.vue";

async function mountSearchArguments(overrides = {}) {
    const http = overrides.http || createMockHttp({
        "get_term_groups.py": { term_groups: [["liberty"], ["freedom"]], total_terms: 2 },
        "get_query_terms.py": ["liberty", "liberties", "libertie"],
    });
    const pinia = createTestPinia();
    const i18n = createTestI18n();
    const config = createTestConfig(overrides.philoConfig);
    const router = createTestRouter({
        name: "concordance", path: "/concordance",
        query: { q: "liberty freedom", report: "concordance" },
    });
    await router.isReady();

    const store = useMainStore();
    store.formData = { ...store.formData, q: "liberty freedom", report: "concordance", method: "proxy", method_arg: "5" };
    store.resultsLength = 100;
    store.description = { start: 1, end: 25, results_per_page: 25, termGroups: [] };

    const wrapper = mount(SearchArguments, {
        props: { resultStart: 1, resultEnd: 25 },
        global: {
            plugins: [pinia, i18n, router],
            provide: { $http: http, $dbUrl: "/testdb", $philoConfig: config },
            stubs: {
                BibliographyCriteria: { template: "<div class='biblio-criteria-stub' />" },
            },
            mocks: { $philoConfig: config, $dbUrl: "/testdb" },
        },
    });

    return { wrapper, http, store };
}

describe("SearchArguments", () => {
    it("fetches term groups on mount", async () => {
        const { http } = await mountSearchArguments();
        await flushPromises();
        const termCalls = http.get.mock.calls.filter(c => c[0].includes("get_term_groups"));
        expect(termCalls.length).toBe(1);
    });

    it("renders bibliography criteria", async () => {
        const { wrapper } = await mountSearchArguments();
        expect(wrapper.find(".biblio-criteria-stub").exists()).toBe(true);
    });

    it("displays query terms after term groups load", async () => {
        const { wrapper } = await mountSearchArguments();
        await flushPromises();
        await nextTick();
        expect(wrapper.text()).toContain("liberty");
    });

    it("renders term group buttons", async () => {
        const { wrapper } = await mountSearchArguments();
        await flushPromises();
        await nextTick();
        const termBtns = wrapper.findAll(".term-group-word");
        expect(termBtns.length).toBe(2);
    });

    it("renders remove button for each term group", async () => {
        const { wrapper } = await mountSearchArguments();
        await flushPromises();
        await nextTick();
        const removeBtns = wrapper.findAll(".close-pill");
        expect(removeBtns.length).toBe(2);
    });

    // --- @click="getQueryTerms(group, index, $event)" ---
    it("opens term expansion dialog on term group click", async () => {
        const { wrapper } = await mountSearchArguments();
        await flushPromises();
        await nextTick();

        await wrapper.find(".term-group-word").trigger("click");
        await flushPromises();
        await nextTick();

        expect(wrapper.find("#query-terms").exists()).toBe(true);
    });

    // --- @click="closeTermsList()" ---
    it("closes dialog on close button click", async () => {
        const { wrapper } = await mountSearchArguments();
        await flushPromises();
        await nextTick();

        await wrapper.find(".term-group-word").trigger("click");
        await flushPromises();
        await nextTick();

        await wrapper.find("#query-terms .close").trigger("click");
        await nextTick();
        expect(wrapper.find("#query-terms").exists()).toBe(false);
    });

    // --- @keydown="handleDialogKeydown" (Escape) ---
    it("closes dialog on Escape key", async () => {
        const { wrapper } = await mountSearchArguments();
        await flushPromises();
        await nextTick();

        await wrapper.find(".term-group-word").trigger("click");
        await flushPromises();
        await nextTick();

        await wrapper.find("#query-terms").trigger("keydown", { key: "Escape" });
        await nextTick();
        expect(wrapper.find("#query-terms").exists()).toBe(false);
    });

    // --- @click="removeFromTermsList(word, groupIndexSelected)" ---
    it("marks word list as changed after removing term", async () => {
        const { wrapper } = await mountSearchArguments();
        await flushPromises();
        await nextTick();

        await wrapper.find(".term-group-word").trigger("click");
        await flushPromises();
        await nextTick();

        const termCloseBtns = wrapper.findAll("#query-terms-list .term-chip-remove");
        if (termCloseBtns.length > 0) {
            // Re-run button is rendered v-if="wordListChanged" — should not be present yet
            const rerunBefore = wrapper.findAll("button").filter(b => b.text().includes("rerun") || b.text().includes("Rerun"));
            expect(rerunBefore.length).toBe(0);

            await termCloseBtns[0].trigger("click");
            await nextTick();

            // After removal, the re-run button should appear
            const rerunAfter = wrapper.findAll("button").filter(b => b.text().includes("rerun") || b.text().includes("Rerun"));
            expect(rerunAfter.length).toBeGreaterThan(0);
        }
    });

    // --- Collocation mode ---
    it("shows collocation text when report is collocation", async () => {
        const { wrapper, store } = await mountSearchArguments();
        store.formData.report = "collocation";
        store.formData.q = "liberty";
        store.formData.colloc_within = "sent";
        store.currentReport = "collocation";
        await nextTick();
        const text = wrapper.text();
        expect(text).toContain("liberty");
    });

    it("says how collocates are counted and filtered: as lemmas, with the values of each property", async () => {
        const { wrapper, store } = await mountSearchArguments({
            philoConfig: { word_attributes: { pos: ["ADJ", "NOUN"], tag: ["NC"] }, word_property_aliases: { pos: "Part of speech" } },
        });
        Object.assign(store.formData, {
            report: "collocation", q: "liberty", colloc_within: "sent", colloc_lemmas: "yes",
            colloc_attr_pos: "NOUN | ADJ", colloc_attr_tag: "NC",
        });
        store.currentReport = "collocation";
        await nextTick();
        const text = wrapper.text().replace(/\s+/g, " ");
        expect(text).toContain("Collocates counted as lemmas");
        expect(text).toContain("Collocates with: Part of speech: ADJ or NOUN; tag: NC");
    });
});

describe("SearchArguments with approximate search", () => {
    it("folds the similar words of a term: liberté (27 similar terms), not the 27 of them", async () => {
        const variants = Array.from({ length: 27 }, (_, i) => `"libert${i}"`).join(" | ");
        const http = createMockHttp({
            "get_term_groups.py": {
                term_groups: [variants],
                approximate_groups: [{ term: "liberté", variants: 27 }],
            },
        });
        const pinia = createTestPinia();
        const config = createTestConfig();
        const query = { q: "liberté", approximate: "yes", approximate_ratio: "90", report: "concordance" };
        const router = createTestRouter({ name: "concordance", path: "/concordance", query });
        await router.isReady();
        const store = useMainStore();
        store.formData = { ...store.formData, ...query };
        store.description = { start: 1, end: 25, results_per_page: 25, termGroups: [] };
        const wrapper = mount(SearchArguments, {
            props: { resultStart: 1, resultEnd: 25 },
            global: {
                plugins: [pinia, createTestI18n(), router],
                provide: { $http: http, $dbUrl: "/testdb", $philoConfig: config },
                stubs: { BibliographyCriteria: { template: "<div />" } },
                mocks: { $philoConfig: config, $dbUrl: "/testdb" },
            },
        });
        await flushPromises();
        const button = wrapper.find(".term-group-word");
        expect(button.text()).toBe("liberté (27 similar terms)");
        expect(wrapper.text()).not.toContain("libert0");
    });
});

describe("SearchArguments similar terms of a later group", () => {
    it("asks for the words of the clicked group, not of the whole query", async () => {
        const foi = '"foi" | "foï"';
        const amour = '"aamour" | "amour" | "âmour"';
        const http = createMockHttp({
            "get_term_groups.py": {
                term_groups: [foi, amour],
                approximate_groups: [{ term: "foi", variants: 2 }, { term: "amour", variants: 3 }],
            },
            "get_query_terms.py": ["aamour", "amour", "âmour"],
        });
        const pinia = createTestPinia();
        const config = createTestConfig();
        const query = { q: "foi amour", approximate: "yes", approximate_ratio: "90", report: "concordance" };
        const router = createTestRouter({ name: "concordance", path: "/concordance", query });
        await router.isReady();
        const store = useMainStore();
        store.formData = { ...store.formData, ...query };
        store.description = { start: 1, end: 25, results_per_page: 25, termGroups: [] };
        const wrapper = mount(SearchArguments, {
            props: { resultStart: 1, resultEnd: 25 },
            global: {
                plugins: [pinia, createTestI18n(), router],
                provide: { $http: http, $dbUrl: "/testdb", $philoConfig: config },
                stubs: { BibliographyCriteria: { template: "<div />" } },
                mocks: { $philoConfig: config, $dbUrl: "/testdb", $scrollTo: vi.fn() },
            },
        });
        await flushPromises();
        await wrapper.findAll(".term-group-word")[1].trigger("click");
        await flushPromises();
        const call = http.get.mock.calls.find(c => c[0].includes("get_query_terms"));
        expect(call[1].params.q).toBe(amour);
        expect(call[1].params.approximate).toBe(0);
    });
});

describe("SearchArguments terms dialog with the keyboard", () => {
    async function openDialog() {
        const http = createMockHttp({
            "get_term_groups.py": { term_groups: ["libert.*"] },
            "get_query_terms.py": ["liberty", "liberties", "libertie"],
        });
        const pinia = createTestPinia();
        const config = createTestConfig();
        const router = createTestRouter({ name: "concordance", path: "/concordance", query: { q: "libert.*", report: "concordance" } });
        await router.isReady();
        const store = useMainStore();
        store.formData = { ...store.formData, q: "libert.*", report: "concordance" };
        store.description = { start: 1, end: 25, results_per_page: 25, termGroups: [] };
        const wrapper = mount(SearchArguments, {
            props: { resultStart: 1, resultEnd: 25 },
            attachTo: document.body, // for the focus
            global: {
                plugins: [pinia, createTestI18n(), router],
                provide: { $http: http, $dbUrl: "/testdb", $philoConfig: config },
                stubs: { BibliographyCriteria: { template: "<div />" } },
                mocks: { $philoConfig: config, $dbUrl: "/testdb" },
            },
        });
        await flushPromises();
        await wrapper.find(".term-group-word").trigger("click");
        await flushPromises();
        await nextTick();
        return wrapper;
    }
    const focusedLabel = () => document.activeElement?.getAttribute("aria-label");

    it("opens on its close button, as a labelled dialog", async () => {
        const wrapper = await openDialog();
        const dialog = wrapper.find("#query-terms");
        expect(dialog.attributes("role")).toBe("dialog");
        expect(wrapper.find(`#${dialog.attributes("aria-labelledby")}`).text()).toBe("Search terms");
        expect(focusedLabel()).toBe("Close");
        wrapper.unmount();
    });

    it("moves between the words with the arrow keys, Home and End", async () => {
        const wrapper = await openDialog();
        const buttons = wrapper.findAll(".term-chip-remove");
        buttons[0].element.focus();
        await buttons[0].trigger("keydown", { key: "ArrowRight" });
        expect(focusedLabel()).toBe("Exclude term: liberties");
        await buttons[1].trigger("keydown", { key: "End" });
        expect(focusedLabel()).toBe("Exclude term: libertie");
        await buttons[2].trigger("keydown", { key: "Home" });
        expect(focusedLabel()).toBe("Exclude term: liberty");
        wrapper.unmount();
    });

    it("keeps the focus on the next word when one is removed", async () => {
        const wrapper = await openDialog();
        const second = wrapper.findAll(".term-chip-remove")[1];
        second.element.focus();
        await second.trigger("click");
        await nextTick();
        expect(focusedLabel()).toBe("Exclude term: libertie");
        expect(wrapper.find("#query-terms [role=status]").text()).toBe("Terms excluded: 1");
        wrapper.unmount();
    });
});
