import { useEffect, useMemo, useState } from "react";
import {
  Activity, ArrowRight, ArrowUpRight, BadgeCheck, BookOpen, Check,
  ChevronRight, CircleHelp, ClipboardList, Clock3, Droplets, FlaskConical,
  Heart, History, Home, LogIn, LogOut, Menu, Moon, Search, ShieldAlert,
  Sparkles, Sun, UserRound, Users, X
} from "lucide-react";
import { apiRequest } from "./api";

const CONCERNS = ["Acne", "Blackheads", "Redness", "Dryness", "Texture", "Pores"];
const EXTRA_CONCERNS = ["Whiteheads", "Pigmentation", "Uneven skin tone", "Dehydration", "Fine lines", "Dullness"];
const COMMON_ALLERGENS = ["Fragrance", "Essential oils", "Lanolin", "Coconut-derived ingredients", "Limonene", "Linalool"];
const emptyProfile = {
  skin_type: "Oily", primary_concern: "Acne", secondary_concerns: [],
  sensitivity: "Medium", allergens: []
};

function hasInsufficientEvidence(result) {
  // RAG reference availability is separate from ML ingredient matching.
  // Only show an unknown result when no ingredient could be matched to the
  // ingredient matrix; missing RAG documents alone must not override the model.
  if (Array.isArray(result?.matched_ingredients)) {
    return result.matched_ingredients.length === 0;
  }
  const matchedCount = Number(result?.features?.matched_ingredient_count);
  return !Number.isFinite(matchedCount) || matchedCount === 0;
}
function hasPersonalAllergenConflict(result) {
  return Array.isArray(result?.personal_allergen_check?.conflicts)
    && result.personal_allergen_check.conflicts.length > 0;
}
function friendlyLabel(result) {
  if (hasPersonalAllergenConflict(result)) return "Use with caution";
  if (hasInsufficientEvidence(result)) return "Not enough information";
  if (result?.predicted_label === "suitable_under_available_evidence") return "Suitable";
  if (result?.predicted_label === "caution") return "Use with caution";
  return "Not enough information";
}
function resultTone(result) {
  if (hasPersonalAllergenConflict(result)) return "caution";
  if (hasInsufficientEvidence(result)) return "unknown";
  if (result?.predicted_label === "suitable_under_available_evidence") return "good";
  if (result?.predicted_label === "caution") return "caution";
  return "unknown";
}
// The history-list endpoint returns the persisted predicted_label, but not
// the full feature/matching payload. Use that saved label directly instead
// of treating absent detail fields as missing ingredient evidence.
function friendlyHistoryLabel(item) {
  if (item?.predicted_label === "suitable_under_available_evidence") return "Suitable";
  if (item?.predicted_label === "caution") return "Use with caution";
  return "Not enough information";
}
function historyResultTone(item) {
  if (item?.predicted_label === "suitable_under_available_evidence") return "good";
  if (item?.predicted_label === "caution") return "caution";
  return "unknown";
}
function explainResult(result) {
  if (hasInsufficientEvidence(result)) return "None of the listed ingredients could be matched to ClevaSkin's ingredient data, so there is not enough matched information to present a meaningful model assessment.";
  const label = result?.predicted_label;
  if (label === "suitable_under_available_evidence") {
    return "Based on the ingredient information available and your saved skin profile, this product appears generally compatible. This is an informational assessment, not a guarantee that the product will suit you.";
  }
  if (label === "caution") {
    return "Some aspects of this product's ingredient profile may be relevant to your skin concerns or sensitivity. Review the considerations below and consider patch testing.";
  }
  return "We could not assess this product confidently because none of its listed ingredients matched the ingredient data currently available.";
}
function getEvidenceItems(result) {
  const items = Array.isArray(result?.evidence) ? result.evidence : [];
  return items.map((x) => typeof x === "string" ? x : (x.text || x.source || x.ingredient || "Relevant ingredient reference"))
    .filter(Boolean).slice(0, 5);
}
function ToggleChip({ value, selected, onClick }) {
  return <button type="button" className={`chip ${selected ? "selected" : ""}`} onClick={onClick}>{selected && <Check size={13}/>} {value}</button>;
}
function Field({ label, children, hint }) {
  return <label className="field"><span>{label}</span>{children}{hint && <small>{hint}</small>}</label>;
}

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem("clevaskin_token") || "");
  const [user, setUser] = useState(null);
  const [profile, setProfile] = useState(null);
  const [page, setPage] = useState("home");
  const [authMode, setAuthMode] = useState("register");
  const [auth, setAuth] = useState({ full_name: "", email: "", password: "" });
  const [profileForm, setProfileForm] = useState(emptyProfile);
  const [authError, setAuthError] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [search, setSearch] = useState("");
  const [productType, setProductType] = useState("");
  const [productTypes, setProductTypes] = useState([]);
  const [products, setProducts] = useState([]);
  const [selectedProduct, setSelectedProduct] = useState(null);
  const [manualMode, setManualMode] = useState(false);
  const [manual, setManual] = useState({ brand: "", product_name: "", product_type: "", ingredients: "" });
  const [assessment, setAssessment] = useState(null);
  const [alternatives, setAlternatives] = useState([]);
  const [alternativesMessage, setAlternativesMessage] = useState("");
  const [discoveryType, setDiscoveryType] = useState("serum");
  const [discoveryLimit, setDiscoveryLimit] = useState("3");
  const [discoveryResults, setDiscoveryResults] = useState(null);
  const [history, setHistory] = useState([]);
  const [historyDetail, setHistoryDetail] = useState(null);
  const [routine, setRoutine] = useState(null);
  const [mobileNav, setMobileNav] = useState(false);

  const authenticated = Boolean(token);
  const clearMessages = () => { setError(""); setNotice(""); };

  async function loadAccount(activeToken) {
    const [me, saved] = await Promise.all([
      apiRequest("/api/auth/me", {}, activeToken),
      apiRequest("/api/profile", {}, activeToken)
    ]);
    setUser(me);
    setProfile(saved);
    if (saved) {
      setProfileForm({
        skin_type: saved.skin_type || "Oily",
        primary_concern: saved.primary_concern || "Acne",
        secondary_concerns: saved.secondary_concerns || [],
        sensitivity: saved.sensitivity || "Medium",
        allergens: saved.allergens || []
      });
      setPage("dashboard");
    } else {
      setProfileForm(emptyProfile);
      setPage("onboarding");
    }
  }

  useEffect(() => {
    if (!token) return;
    loadAccount(token).catch((e) => {
      localStorage.removeItem("clevaskin_token");
      setToken("");
      setUser(null);
      setProfile(null);
      setError(e.message);
    });
  }, [token]);

  useEffect(() => {
    if (!token) return;
    apiRequest("/api/products/types", {}, token).then((d) => setProductTypes(d.product_types || [])).catch(() => {});
  }, [token]);

  async function submitAuth(e) {
    e.preventDefault(); setBusy(true); setAuthError("");
    try {
      const endpoint = authMode === "register" ? "/api/auth/register" : "/api/auth/login";
      const payload = authMode === "register"
        ? { full_name: auth.full_name, email: auth.email, password: auth.password }
        : { email: auth.email, password: auth.password };
      const data = await apiRequest(endpoint, { method: "POST", body: JSON.stringify(payload) });
      localStorage.setItem("clevaskin_token", data.access_token);
      setToken(data.access_token);
      setUser(data.user);
    } catch (e2) { setAuthError(e2.message); }
    finally { setBusy(false); }
  }

  function logout() {
    localStorage.removeItem("clevaskin_token");
    setToken(""); setUser(null); setProfile(null); setAssessment(null);
    setPage("home"); setProducts([]); setSelectedProduct(null);
  }

  async function saveProfile(e) {
    e?.preventDefault(); clearMessages(); setBusy(true);
    try {
      const data = await apiRequest("/api/profile", {
        method: "PUT",
        body: JSON.stringify(profileForm)
      }, token);
      setProfile(data); setNotice("Your skin profile has been saved.");
      setPage("dashboard");
    } catch (e2) { setError(e2.message); }
    finally { setBusy(false); }
  }

  async function searchProducts(e) {
    e?.preventDefault(); clearMessages(); setSelectedProduct(null); setAssessment(null);
    if (search.trim().length < 2) { setError("Enter at least two characters to search."); return; }
    setBusy(true);
    try {
      const params = new URLSearchParams({ q: search.trim(), limit: "15" });
      if (productType) params.set("product_type", productType);
      const data = await apiRequest(`/api/products/search?${params}`, {}, token);
      setProducts(data.results || []);
      if (!data.results?.length) setNotice("No catalogue match found. You can enter the ingredient list manually.");
    } catch (e2) { setError(e2.message); }
    finally { setBusy(false); }
  }

  async function chooseProduct(item) {
    clearMessages(); setBusy(true); setSelectedProduct(null); setAssessment(null);
    try {
      const detail = await apiRequest(`/api/products/${item.product_id}`, {}, token);
      if (!detail.ingredient_available || !detail.ingredients?.trim()) {
        setManual({ brand: detail.brand, product_name: detail.product_name, product_type: detail.product_type, ingredients: "" });
        setManualMode(true);
        setError("This catalogue product does not have an ingredient list. Please add the list from its packaging.");
      } else {
        setSelectedProduct(detail);
        setManualMode(false);
      }
    } catch (e2) { setError(e2.message); }
    finally { setBusy(false); }
  }

  async function runAssessment(payload) {
    clearMessages(); setBusy(true); setAssessment(null);
    try {
      const data = await apiRequest("/api/assessment/product", {
        method: "POST",
        body: JSON.stringify({ ...payload, profile_id: profile.profile_id })
      }, token);
      setAssessment(data); setAlternatives([]); setAlternativesMessage(""); setPage("assess"); setNotice("Your product assessment is ready.");
      const allergenCheck = data.personal_allergen_check || {};
      const needsAlternatives = data.predicted_label === "caution"
        || data.ingredient_level_evidence_found === false
        || data.evidence_quality === "no_ingredient_level_evidence"
        || (Array.isArray(allergenCheck.conflicts) && allergenCheck.conflicts.length > 0)
        || allergenCheck.status === "check_unavailable";
      if (needsAlternatives) {
        try {
          const params = new URLSearchParams({
            product_type: data.product_type,
            exclude_product_name: data.product_name,
            limit: "3"
          });
          const suggested = await apiRequest(`/api/products/recommendations?${params}`, {}, token);
          setAlternatives(suggested.recommendations || []);
          setAlternativesMessage(suggested.message || "");
        } catch (recommendationError) {
          console.error("Alternative product request failed:", recommendationError);
          setAlternativesMessage(`We couldn't load alternatives right now: ${recommendationError.message}`);
        }
      }
      await loadHistory();
    } catch (e2) { setError(e2.message); }
    finally { setBusy(false); }
  }

  async function submitManual(e) {
    e.preventDefault();
    if (!manual.ingredients.trim()) { setError("Please enter the full ingredient list."); return; }
    await runAssessment(manual);
  }

  async function loadDiscovery(e) {
    e?.preventDefault(); clearMessages(); setBusy(true); setDiscoveryResults(null);
    try {
      const params = new URLSearchParams({ product_type: discoveryType, limit: discoveryLimit });
      const data = await apiRequest(`/api/products/recommendations?${params}`, {}, token);
      setDiscoveryResults(data);
    } catch (e2) { setError(e2.message); }
    finally { setBusy(false); }
  }

  async function loadHistory() {
    try { setHistory(await apiRequest("/api/assessments?limit=50", {}, token)); }
    catch (e) { setError(e.message); }
  }
  async function openHistoryItem(id) {
    clearMessages(); setBusy(true);
    try {
      const d = await apiRequest(`/api/assessments/${id}`, {}, token);
      setHistoryDetail(d); setPage("history");
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  async function deleteHistoryItem(id) {
    if (!window.confirm("Delete this assessment from your history?")) return;
    try {
      await apiRequest(`/api/assessments/${id}`, { method: "DELETE" }, token);
      setHistory((old) => old.filter((x) => x.id !== id));
      if (historyDetail?.id === id) setHistoryDetail(null);
    } catch (e) { setError(e.message); }
  }
  async function loadRoutines() {
    clearMessages(); setBusy(true);
    try {
      const latest = await apiRequest("/api/routines/latest", {}, token).catch(() => null);
      setRoutine(latest);
      setPage("routine");
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  async function generateRoutine() {
    clearMessages(); setBusy(true);
    try {
      const d = await apiRequest("/api/routines/generate", { method: "POST" }, token);
      setRoutine(d);
      setNotice("Your routine has been generated.");
    } catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  function go(next) {
    clearMessages(); setMobileNav(false); setPage(next);
    if (next === "history") { setHistoryDetail(null); loadHistory(); }
    if (next === "routine") loadRoutines();
    if (next === "assess") { setAssessment(null); setSelectedProduct(null); setProducts([]); setManualMode(false); }
  }

  const navItems = [
    ["dashboard", Home, "Overview"], ["assess", Search, "Find a product"],
    ["discover", Sparkles, "Discover for my skin"], ["routine", Sparkles, "My routine"], ["history", History, "Assessment history"],
    ["profile", UserRound, "My skin profile"]
  ];

  if (!authenticated) {
    return (
      <>
        <header className="public-nav">
          <button className="wordmark" onClick={() => setPage("home")}><span className="logo-mark"><Droplets size={19}/></span> clevaskin</button>
          <nav><a href="#features">Features</a><a href="#how">How it works</a><a href="#approach">Our approach</a></nav>
          <div className="nav-actions">
            <button className="text-button" onClick={() => {setAuthMode("login");setPage("auth");}}>Log in</button>
            <button className="button button-dark" onClick={() => {setAuthMode("register");setPage("auth");}}>Get started <ArrowUpRight size={16}/></button>
          </div>
        </header>
        {page === "auth" ? (
          <main className="auth-layout">
            <section className="auth-story"><span className="eyebrow">A MORE PERSONAL WAY TO CHOOSE SKINCARE</span><h1>Understand what you're putting on your skin.</h1><p>Get product insights shaped around your skin profile, concerns and declared allergens.</p><div className="auth-note"><ShieldAlert size={18}/> ClevaSkin provides informational guidance, not medical diagnosis.</div></section>
            <section className="auth-card">
              <div className="auth-tabs"><button className={authMode==="login"?"active":""} onClick={()=>setAuthMode("login")}>Log in</button><button className={authMode==="register"?"active":""} onClick={()=>setAuthMode("register")}>Create account</button></div>
              <h2>{authMode==="register"?"Create your account":"Welcome back"}</h2><p className="muted">{authMode==="register"?"Start with a skin profile tailored to you.":"Continue your skincare journey."}</p>
              <form onSubmit={submitAuth}>
                {authMode==="register" && <Field label="Full name"><input required minLength="2" autoComplete="name" value={auth.full_name} onChange={e=>setAuth({...auth,full_name:e.target.value})} placeholder="Your name"/></Field>}
                <Field label="Email address"><input required type="email" autoComplete="email" value={auth.email} onChange={e=>setAuth({...auth,email:e.target.value})} placeholder="you@example.com"/></Field>
                <Field label="Password"><input required type="password" minLength={authMode==="register"?8:1} autoComplete={authMode==="register"?"new-password":"current-password"} value={auth.password} onChange={e=>setAuth({...auth,password:e.target.value})} placeholder="At least 8 characters"/></Field>
                {authError && <div className="alert error">{authError}</div>}
                <button className="button button-dark button-wide" disabled={busy}>{busy?"Please wait…":authMode==="register"?"Create account":"Log in"} <ArrowRight size={17}/></button>
              </form>
              <p className="fine-print">By continuing, you agree to use ClevaSkin as an informational tool. It does not replace professional medical advice.</p>
            </section>
          </main>
        ) : (
          <main>
            <section className="hero-section">
              <div className="hero-copy"><span className="eyebrow">SKINCARE, WITH MORE CLARITY</span><h1>Find skincare that makes sense for <em>your skin.</em></h1><p>Explore product ingredients with insights based on your skin type, concerns, sensitivity and declared allergens.</p><div className="hero-actions"><button className="button button-dark" onClick={()=>{setAuthMode("register");setPage("auth");}}>Build my skin profile <ArrowRight size={17}/></button><a href="#how" className="quiet-link">See how it works <ChevronRight size={16}/></a></div><div className="hero-trust"><span><Check size={15}/> Personalised profile</span><span><Check size={15}/> Ingredient-aware insights</span></div></div>
              <div className="hero-art"><div className="art-orbit orbit-one"></div><div className="art-orbit orbit-two"></div><div className="art-center"><Droplets size={52}/><span>care, considered</span></div><div className="floating-card card-top"><Sparkles size={17}/><span>Made around your skin</span></div><div className="floating-card card-bottom"><ShieldAlert size={17}/><span>Personal allergen checks</span></div></div>
            </section>
            <section className="value-strip"><div><strong>01</strong><span>Personalise your profile</span></div><div><strong>02</strong><span>Assess individual products</span></div><div><strong>03</strong><span>Discover recommendations</span></div><div><strong>04</strong><span>Build a daily routine</span></div></section>
            <section className="features-section" id="features">
              <div className="section-intro"><span className="eyebrow">WHAT YOU CAN DO WITH CLEVASKIN</span><h2>More than a product checker.<br/><em>A clearer skincare toolkit.</em></h2><p>Explore products, understand ingredient information and organise a routine around your saved skin profile.</p></div>
              <div className="feature-grid">
                <article className="feature-card feature-card-primary"><span className="feature-icon"><Search/></span><span className="feature-kicker">PRODUCT ASSESSMENT</span><h3>Check a product before you try it</h3><p>Search the product catalogue or enter an ingredient list to see an assessment shaped by your skin type, concerns, sensitivity and declared allergens.</p><button className="feature-link" onClick={()=>{setAuthMode("register");setPage("auth");}}>Explore product assessments <ArrowRight size={16}/></button></article>
                <article className="feature-card"><span className="feature-icon"><Sparkles/></span><span className="feature-kicker">PERSONALISED DISCOVERY</span><h3>Find products by type</h3><p>Looking for a serum, cleanser, moisturiser or another product type? Get recommendations screened against your saved skin profile.</p><button className="feature-link" onClick={()=>{setAuthMode("register");setPage("auth");}}>Discover recommendations <ArrowRight size={16}/></button></article>
                <article className="feature-card"><span className="feature-icon"><ClipboardList/></span><span className="feature-kicker">ROUTINE BUILDER</span><h3>Bring your routine together</h3><p>Generate a suggested morning and evening routine with product options selected using your profile and the available ingredient information.</p><button className="feature-link" onClick={()=>{setAuthMode("register");setPage("auth");}}>Build a routine <ArrowRight size={16}/></button></article>
                <article className="feature-card"><span className="feature-icon"><BookOpen/></span><span className="feature-kicker">INGREDIENT EXPLANATIONS</span><h3>Understand the reasons behind a result</h3><p>See relevant ingredient signals, available reference information, screening considerations and declared personal allergen matches—with uncertainty made clear.</p><button className="feature-link" onClick={()=>{setAuthMode("register");setPage("auth");}}>Understand the approach <ArrowRight size={16}/></button></article>
              </div>
            </section>
            <section className="how-section" id="how"><div className="section-intro"><span className="eyebrow">HOW IT WORKS</span><h2>Start with your skin.<br/><em>Explore with more context.</em></h2></div><div className="steps-grid"><article><span className="step-icon"><UserRound/></span><small>STEP 01</small><h3>Create your skin profile</h3><p>Add your skin type, primary concern, sensitivity and any declared allergens. Your saved profile personalises the tools you use.</p></article><article><span className="step-icon"><Search/></span><small>STEP 02</small><h3>Assess or discover products</h3><p>Check a product you already have, or browse recommendations by product type using your saved profile.</p></article><article><span className="step-icon"><ClipboardList/></span><small>STEP 03</small><h3>Build a routine</h3><p>Explore suggested morning and evening product steps selected using the available catalogue and screening criteria.</p></article><article><span className="step-icon"><ShieldAlert/></span><small>STEP 04</small><h3>Review the reasoning</h3><p>Understand ingredient signals, evidence availability and allergen considerations before making your own decision.</p></article></div></section>
            <section className="approach-section" id="approach"><div><span className="eyebrow">OUR APPROACH</span><h2>Useful guidance.<br/><em>Honest about uncertainty.</em></h2></div><p>ClevaSkin combines your saved skin profile with available product ingredient information and supporting references. When information is missing, we say so. Results are informational and cannot predict individual reactions or replace advice from a qualified dermatologist.</p></section>
            <footer className="public-footer"><span className="wordmark"><span className="logo-mark"><Droplets size={18}/></span> clevaskin</span><span>Skincare decisions, made clearer.</span><span>© {new Date().getFullYear()} ClevaSkin</span></footer>
          </main>
        )}
      </>
    );
  }

  return (
    <div className="app-layout">
      <aside className={`sidebar ${mobileNav?"open":""}`}>
        <button className="wordmark side-wordmark" onClick={()=>go("dashboard")}><span className="logo-mark"><Droplets size={19}/></span> clevaskin</button>
        <div className="side-label">YOUR SPACE</div>
        <nav>{navItems.map(([key,Icon,label])=><button key={key} className={page===key?"active":""} onClick={()=>go(key)}><Icon size={18}/>{label}</button>)}</nav>
        <div className="sidebar-bottom"><div className="profile-mini"><span className="avatar">{(user?.full_name||"C").slice(0,1).toUpperCase()}</span><div><strong>{user?.full_name||"Your account"}</strong><small>{profile?.profile_name||"Skin profile"}</small></div></div><button className="logout-button" onClick={logout}><LogOut size={17}/> Log out</button></div>
      </aside>
      <main className="workspace">
        <header className="workspace-top"><button className="mobile-menu" onClick={()=>setMobileNav(!mobileNav)}><Menu/></button><div><span className="eyebrow">YOUR SKINCARE SPACE</span><h1>{({dashboard:"Your overview",assess:"Find a product",discover:"Discover products for your skin",routine:"Your routine",history:"Assessment history",profile:"Your skin profile"})[page]||"ClevaSkin"}</h1></div><div className="top-user"><span className="avatar">{(user?.full_name||"C").slice(0,1).toUpperCase()}</span><span>{user?.full_name||"Account"}</span></div></header>
        {error && <div className="alert error"><span>{error}</span><button onClick={()=>setError("")}><X size={16}/></button></div>}
        {notice && <div className="alert success"><span>{notice}</span><button onClick={()=>setNotice("")}><X size={16}/></button></div>}

        {page==="onboarding" && <section className="panel onboarding-panel"><span className="eyebrow">LET'S GET TO KNOW YOUR SKIN</span><h2>Your skin, your starting point.</h2><p className="muted">A few details help us personalise product insights. You can update these answers anytime.</p><form onSubmit={saveProfile} className="questionnaire">
          <div className="question"><h3>01 · How would you describe your skin?</h3><div className="choice-grid">{["Dry","Oily","Combination","Normal"].map(v=><button type="button" className={`choice ${profileForm.skin_type===v?"chosen":""}`} onClick={()=>setProfileForm({...profileForm,skin_type:v})} key={v}><strong>{v}</strong><small>{({Dry:"Often feels tight or flaky",Oily:"Often looks shiny",Combination:"Oily in some areas, dry in others",Normal:"Generally balanced"})[v]}</small></button>)}</div></div>
          <div className="question"><h3>02 · What is your main skin concern?</h3><p className="muted">Choose the one you would most like product insights to consider.</p><div className="chip-wrap">{CONCERNS.map(v=><ToggleChip key={v} value={v} selected={profileForm.primary_concern===v} onClick={()=>setProfileForm({...profileForm,primary_concern:v})}/>)}</div></div>
          <div className="question"><h3>03 · Any other concerns? <small>Optional · Select all that apply</small></h3><div className="chip-wrap">{[...CONCERNS.filter(x=>x!==profileForm.primary_concern),...EXTRA_CONCERNS].map(v=><ToggleChip key={v} value={v} selected={profileForm.secondary_concerns.includes(v)} onClick={()=>setProfileForm({...profileForm,secondary_concerns:profileForm.secondary_concerns.includes(v)?profileForm.secondary_concerns.filter(x=>x!==v):[...profileForm.secondary_concerns,v]})}/>)}</div></div>
          <div className="question"><h3>04 · How sensitive is your skin?</h3><div className="choice-grid three">{["Low","Medium","High"].map(v=><button type="button" className={`choice ${profileForm.sensitivity===v?"chosen":""}`} onClick={()=>setProfileForm({...profileForm,sensitivity:v})} key={v}><strong>{v}</strong><small>{({Low:"Rarely reacts",Medium:"Sometimes reacts",High:"Often reacts or feels irritated"})[v]}</small></button>)}</div></div>
          <div className="question"><h3>05 · Do you have any known allergens? <small>Optional</small></h3><p className="muted">Only add allergens you already know or have been told to avoid. Skin sensitivity and allergy are not the same thing.</p><div className="chip-wrap">{COMMON_ALLERGENS.map(v=><ToggleChip key={v} value={v} selected={profileForm.allergens.includes(v)} onClick={()=>setProfileForm({...profileForm,allergens:profileForm.allergens.includes(v)?profileForm.allergens.filter(x=>x!==v):[...profileForm.allergens,v]})}/>)}</div><input className="custom-allergen" placeholder="Add another allergen and press Enter" onKeyDown={e=>{if(e.key==="Enter"&&e.currentTarget.value.trim()){e.preventDefault();const v=e.currentTarget.value.trim();if(!profileForm.allergens.includes(v))setProfileForm({...profileForm,allergens:[...profileForm.allergens,v]});e.currentTarget.value="";}}}/><small className="helper">Leave this blank if you do not know of any allergens.</small></div>
          <button className="button button-dark" disabled={busy}>{busy?"Saving your profile…":"Save my skin profile"} <ArrowRight size={17}/></button>
        </form></section>}

        {page==="dashboard" && <><section className="welcome-panel"><div><span className="eyebrow">WELCOME BACK</span><h2>Hello, {user?.full_name?.split(" ")[0]||"there"}.</h2><p>Your skin profile is ready. What would you like to explore today?</p><button className="button button-dark" onClick={()=>go("assess")}>Find a product <ArrowRight size={17}/></button></div><div className="welcome-art"><Sparkles size={44}/></div></section><div className="dashboard-grid"><article className="panel profile-summary"><div className="panel-heading"><div><span className="eyebrow">YOUR PROFILE</span><h3>Your skin at a glance</h3></div><button className="subtle-link" onClick={()=>go("profile")}>Edit <ArrowUpRight size={15}/></button></div><div className="profile-tags"><span>{profile?.skin_type||"Skin type not set"}</span><span>{profile?.primary_concern||"No concern set"}</span><span>{profile?.sensitivity||"Sensitivity not set"} sensitivity</span></div><p className="muted">{profile?.profile_name||`Assigned profile ${profile?.profile_id||""}`}</p><small className="helper">{profile?.profile_mapping_note||"Your profile is used to personalise product assessments."}</small></article><article className="panel action-card"><span className="action-icon"><Sparkles/></span><h3>Build a routine</h3><p className="muted">Explore a suggested morning and evening routine based on your saved profile.</p><button className="subtle-link" onClick={()=>go("routine")}>View routine builder <ArrowRight size={15}/></button></article><article className="panel action-card"><span className="action-icon"><ClipboardList/></span><h3>Past assessments</h3><p className="muted">Return to products you've already explored.</p><button className="subtle-link" onClick={()=>go("history")}>View history <ArrowRight size={15}/></button></article></div></>}

        {page==="profile" && <section className="panel onboarding-panel"><span className="eyebrow">PERSONALISE YOUR EXPERIENCE</span><h2>Update your skin profile</h2><p className="muted">Your saved profile is used for future assessments and routines.</p><form onSubmit={saveProfile} className="questionnaire">
          <div className="question"><h3>Skin type</h3><div className="chip-wrap">{["Dry","Oily","Combination","Normal"].map(v=><ToggleChip key={v} value={v} selected={profileForm.skin_type===v} onClick={()=>setProfileForm({...profileForm,skin_type:v})}/>)}</div></div>
          <div className="question"><h3>Primary concern</h3><div className="chip-wrap">{CONCERNS.map(v=><ToggleChip key={v} value={v} selected={profileForm.primary_concern===v} onClick={()=>setProfileForm({...profileForm,primary_concern:v})}/>)}</div></div>
          <div className="question"><h3>Other concerns</h3><div className="chip-wrap">{[...CONCERNS.filter(x=>x!==profileForm.primary_concern),...EXTRA_CONCERNS].map(v=><ToggleChip key={v} value={v} selected={profileForm.secondary_concerns.includes(v)} onClick={()=>setProfileForm({...profileForm,secondary_concerns:profileForm.secondary_concerns.includes(v)?profileForm.secondary_concerns.filter(x=>x!==v):[...profileForm.secondary_concerns,v]})}/>)}</div></div>
          <div className="question"><h3>Sensitivity</h3><div className="chip-wrap">{["Low","Medium","High"].map(v=><ToggleChip key={v} value={v} selected={profileForm.sensitivity===v} onClick={()=>setProfileForm({...profileForm,sensitivity:v})}/>)}</div></div>
          <div className="question"><h3>Known allergens <small>Optional</small></h3><div className="chip-wrap">{COMMON_ALLERGENS.map(v=><ToggleChip key={v} value={v} selected={profileForm.allergens.includes(v)} onClick={()=>setProfileForm({...profileForm,allergens:profileForm.allergens.includes(v)?profileForm.allergens.filter(x=>x!==v):[...profileForm.allergens,v]})}/>)}</div><input className="custom-allergen" placeholder="Add a custom allergen and press Enter" onKeyDown={e=>{if(e.key==="Enter"&&e.currentTarget.value.trim()){e.preventDefault();const v=e.currentTarget.value.trim();setProfileForm({...profileForm,allergens:[...profileForm.allergens,v]});e.currentTarget.value="";}}}/></div>
          <button className="button button-dark" disabled={busy}>Save changes <ArrowRight size={17}/></button>
        </form></section>}

        {page==="assess" && <section className="panel product-finder"><span className="eyebrow">PERSONALISED PRODUCT CHECK</span><h2>What product are you considering?</h2><p className="muted">Search by product or brand. We only use the ingredient list for the exact catalogue match you select.</p><form className="search-form" onSubmit={searchProducts}><div className="search-input"><Search size={19}/><input value={search} onChange={e=>setSearch(e.target.value)} placeholder="Type a product name" minLength={2}/></div><select value={productType} onChange={e=>setProductType(e.target.value)}><option value="">All product types</option>{productTypes.map(t=><option key={t}>{t}</option>)}</select><button className="button button-dark" disabled={busy}>{busy?"Searching…":"Search"}</button></form>
          {products.length>0 && <div className="product-results"><div className="panel-heading"><h3>Catalogue matches</h3><small>{products.length} results</small></div>{products.map(p=><button className={`product-row ${selectedProduct?.product_id===p.product_id?"picked":""}`} key={p.product_id} onClick={()=>chooseProduct(p)}><span className="product-placeholder"><Droplets/></span><span className="product-info"><strong>{p.product_name}</strong><small>{p.brand} · {p.product_type}{p.country?` · ${p.country}`:""}</small></span><span className="ingredient-state">{p.ingredient_available?"Ingredients listed":"Ingredients unavailable"}</span><ChevronRight size={18}/></button>)}</div>}
          <div className="manual-divider"><span>Can't find your product?</span></div><button className="manual-toggle" onClick={()=>{setManualMode(!manualMode);setSelectedProduct(null);setError("");}}>Enter ingredients manually <ArrowRight size={16}/></button>
          {selectedProduct && <div className="selected-product"><div className="selected-top"><div><span className="eyebrow">SELECTED CATALOGUE PRODUCT</span><h3>{selectedProduct.product_name}</h3><p>{selectedProduct.brand} · {selectedProduct.product_type}</p></div><BadgeCheck size={24}/></div><p className="ingredient-preview">{selectedProduct.ingredients.slice(0,260)}{selectedProduct.ingredients.length>260?"…":""}</p><button className="button button-dark" disabled={busy} onClick={()=>runAssessment({brand:selectedProduct.brand,product_name:selectedProduct.product_name,product_type:selectedProduct.product_type,ingredients:selectedProduct.ingredients})}>{busy?"Assessing…":"Assess this product"} <ArrowRight size={17}/></button></div>}
          {manualMode && <form className="manual-form" onSubmit={submitManual}><h3>Enter product details</h3><div className="form-two"><Field label="Brand"><input required value={manual.brand} onChange={e=>setManual({...manual,brand:e.target.value})} placeholder="Brand name"/></Field><Field label="Product name"><input required value={manual.product_name} onChange={e=>setManual({...manual,product_name:e.target.value})} placeholder="Product name"/></Field></div><Field label="Product type"><select required value={manual.product_type} onChange={e=>setManual({...manual,product_type:e.target.value})}><option value="">Choose product type</option>{productTypes.map(t=><option key={t}>{t}</option>)}{manual.product_type&&!productTypes.includes(manual.product_type)&&<option>{manual.product_type}</option>}</select></Field><Field label="Full ingredient list" hint="Copy the complete INCI list from the product packaging or official product page."><textarea required rows={6} value={manual.ingredients} onChange={e=>setManual({...manual,ingredients:e.target.value})} placeholder="Aqua, Glycerin, …"/></Field><button className="button button-dark" disabled={busy}>{busy?"Assessing…":"Assess ingredients"} <ArrowRight size={17}/></button></form>}
        </section>}

        {page==="assess" && assessment && <section className="panel result-card"><span className="eyebrow">YOUR PRODUCT INSIGHT</span><div className={`result-banner ${resultTone(assessment)}`}><div><span className="result-kicker">ASSESSMENT</span><h2>{friendlyLabel(assessment)}</h2></div><span className="result-symbol">{assessment.predicted_label==="suitable_under_available_evidence"?<Check/>:assessment.predicted_label==="caution"?<ShieldAlert/>:<CircleHelp/>}</span></div><h3>{assessment.product_name}</h3><p className="muted">{assessment.brand} · {assessment.product_type}</p><div className="explanation-block customer-explanation">
            <h4>{assessment.customer_explanation?.heading || "Why this result?"}</h4>
            <p>{assessment.customer_explanation?.intro || explainResult(assessment)}</p>
            {assessment.customer_explanation?.reasons?.length > 0
              ? <ul className="customer-reasons">{assessment.customer_explanation.reasons.map((reason,i)=><li key={i}>{reason}</li>)}</ul>
              : <p>{explainResult(assessment)}</p>}
            {assessment.customer_explanation?.ingredient_references?.length > 0 &&
              <div className="ingredient-reference-list"><strong>Ingredients with supporting references</strong><div>{assessment.customer_explanation.ingredient_references.map(name=><span key={name}>{name}</span>)}</div></div>}
            <small>{assessment.customer_explanation?.model_note || "The explanation reflects available ingredient data and model signals, not clinical proof."}</small>
          </div>
          {assessment.personal_allergen_check && <div className={`allergen-box ${assessment.personal_allergen_check.conflicts?.length?"allergen-danger":""}`}><div><ShieldAlert size={19}/><strong>{assessment.personal_allergen_check.conflicts?.length?"Personal allergen match identified":"Personal allergen check"}</strong></div><p>{assessment.personal_allergen_check.notice}</p>{assessment.personal_allergen_check.conflicts?.length>0 && <ul>{assessment.personal_allergen_check.conflicts.map((x,i)=><li key={i}>{typeof x==="string"?x:JSON.stringify(x)}</li>)}</ul>}{assessment.personal_allergen_check.unresolved?.length>0&&<small>Could not confidently check: {assessment.personal_allergen_check.unresolved.join(", ")}</small>}</div>}
          {alternatives.length > 0 && <section className="alternatives-section">
            <span className="eyebrow">OTHER OPTIONS TO EXPLORE</span>
            <h3>These products may be worth comparing</h3>
            <p className="muted">We found products in the same category that passed our current profile and ingredient screening. Review each ingredient list before choosing.</p>
            <div className="alternative-grid">{alternatives.map(item=><article className="alternative-card" key={item.product_id}>
              <strong>{item.product_name}</strong><small>{item.brand} · {item.product_type}</small>
              <p>{item.reason}</p><span className="alternative-coverage">{Math.round((item.ingredient_coverage||0)*100)}% ingredient coverage</span>
              {friendlyLabel(assessment) !== "Use with caution" && <button className="subtle-link" onClick={()=>{setAssessment(null);setAlternatives([]);chooseProduct(item);}}>Search this product <ArrowRight size={14}/></button>}
            </article>)}</div>
          </section>}
          {alternativesMessage && alternatives.length===0 && <div className="alternatives-section"><h3>Other options</h3><p className="muted">{alternativesMessage}</p></div>}
          <p className="disclaimer"><ShieldAlert size={16}/> This is an informational assessment based on available data. It is not a medical diagnosis, allergy test or guarantee of product safety. Patch test new products and consult a dermatologist for persistent or severe concerns.</p><button className="button button-outline" onClick={()=>go("assess")}>Assess another product</button>
        </section>}

        {page==="discover" && <section className="panel discovery-page">
          <span className="eyebrow">PERSONALISED PRODUCT DISCOVERY</span>
          <h2>Explore products for your skin.</h2>
          <p className="muted">Choose a product type and we’ll screen the 1,000-product prototype catalogue using your saved skin profile, declared allergens, ingredient coverage and existing model.</p>
          <form className="discovery-controls" onSubmit={loadDiscovery}>
            <Field label="What type of product are you looking for?">
              <select value={discoveryType} onChange={e=>{setDiscoveryType(e.target.value);setDiscoveryResults(null);}}>
                <option value="serum">Serum</option>
                <option value="general_moisturizer">General Moisturizer</option>
                <option value="face_cleanser">Face Cleanser</option>
                <option value="sunscreen">Sunscreen</option>
                <option value="toner">Toner</option>
                <option value="facial_treatment">Facial Treatment</option>
                <option value="eye_moisturizer">Eye Moisturizer</option>
                <option value="sheet_mask">Sheet Mask</option>
                <option value="exfoliator">Exfoliator</option>
                <option value="wet_mask">Wet Mask</option>
                <option value="day_moisturizer">Day Moisturizer</option>
                <option value="night_moisturizer">Night Moisturizer</option>
                <option value="oil">Oil</option>
                <option value="essence">Essence</option>
                <option value="overnight_mask">Overnight Mask</option>
              </select>
            </Field>
            <Field label="How many recommendations?">
              <select value={discoveryLimit} onChange={e=>setDiscoveryLimit(e.target.value)}><option value="3">3 products</option><option value="5">5 products</option></select>
            </Field>
            <button className="button button-dark" disabled={busy}>{busy?"Finding products…":"Find products for my skin"} <ArrowRight size={17}/></button>
          </form>
          {discoveryResults && <div className="discovery-results">
            <p className="muted">{discoveryResults.message}</p>
            {discoveryResults.recommendations?.length>0 ? <div className="discovery-grid">{discoveryResults.recommendations.map(item=><article className="discovery-card" key={item.product_id}>
              <div className="discovery-card-head"><div><strong>{item.product_name}</strong><small>{item.brand} · {item.product_type}</small></div></div>
              <p>{item.explanation?.summary}</p>
              {item.explanation?.ingredient_cues?.length>0 && <div className="cue-list"><strong>Relevant ingredient cues</strong><div>{item.explanation.ingredient_cues.map(x=><span key={x}>{x}</span>)}</div></div>}
              <div className={`evidence-status evidence-${item.ingredient_evidence?.level||"unavailable"}`}><strong>{item.ingredient_evidence?.label||"No ingredient references found"}</strong></div>
              {item.allergen_review_required && <div className="review-warning">Some allergen information could not be confirmed. Check the full product label before use.</div>}
              <div className="discovery-metrics"><span>{Math.round((item.ingredient_coverage||0)*100)}% ingredient coverage</span></div>
              {item.explanation?.additional_cautions?.map((note,i)=><p className="muted" key={i}>{note}</p>)}
            </article>)}</div> : <div className="empty-note">No products passed the current screening for this category and profile.</div>}
            {discoveryResults.excluded_reasons?.length>0 && <section className="exclusion-panel"><h3>Why some products were not recommended</h3><p className="muted">These are the screening reasons recorded across the products considered in this category. A product may be excluded by more than one stage.</p>{discoveryResults.excluded_reasons.map(reason=><div className="exclusion-row" key={reason.code}><span className="exclusion-count">{reason.count}</span><p>{reason.explanation}</p></div>)}</section>}
            <small className="discovery-footnote">Recommendations are options to explore, not guarantees of suitability or safety. The prototype model is not clinically validated. Introduce products carefully and patch test where appropriate.</small>
          </div>}
        </section>}

        {page==="routine" && <section className="panel routine-page"><div className="routine-intro"><div><span className="eyebrow">YOUR PERSONAL ROUTINE</span><h2>A simple routine, built around your skin.</h2><p className="muted">We'll suggest practical steps using your saved skin profile and available catalogue information. The same profile, allergens and catalogue usually produce the same routine, so we show your latest version rather than a list of duplicate routines. Rebuild it after changing your profile or declared allergens.</p></div><button className="button button-dark" onClick={generateRoutine} disabled={busy}>{busy?"Building…":"Generate a routine"} <Sparkles size={17}/></button></div>
          <div className="routine-plan"><div><span className="routine-plan-icon morning"><Sun size={18}/></span><div><strong>Morning · 3 steps</strong><p>Cleanse → Moisturise → Sunscreen</p><small>Start fresh, keep skin comfortable and finish with sun protection.</small></div></div><div><span className="routine-plan-icon evening"><Moon size={18}/></span><div><strong>Evening · up to 3 steps</strong><p>Cleanse → Treatment → Moisturise</p><small>Remove the day's build-up, add a targeted step if available, then moisturise.</small></div></div></div>
          {routine?.routine_json && <><div className="routine-meta"><span><BadgeCheck size={15}/> Profile {routine.profile_id}</span><span><Clock3 size={15}/> {new Date(routine.created_at).toLocaleString()}</span></div><div className="routine-columns">{["morning","evening"].map(period=><div className="routine-column" key={period}><h3>{period==="morning"?<Sun/>:<Moon/>}{period} routine</h3>{(routine.routine_json[period]||[]).map((p,i)=><article className="routine-product" key={p.product_id||i}><span className="routine-step">{i+1}</span><div><strong>{p.product_name}</strong><small>{p.brand} · {p.product_type}</small><p className="routine-reason">{p.reason || "Selected as a candidate for your saved skin profile."}</p><div className="routine-tags"><span>{p.predicted_label==="suitable_under_available_evidence"?"Suitable":"Use with caution"}</span><span>{Math.round((p.ingredient_coverage||0)*100)}% ingredient coverage</span></div></div></article>)}{!(routine.routine_json[period]||[]).length&&<p className="empty-note">No products were selected for this routine.</p>}</div>)}</div><p className="disclaimer">Routine suggestions are informational and based on the available prototype catalogue. Introduce products gradually and follow product directions.</p></>}
          {!routine && <div className="empty-state routine-empty"><Sparkles size={30}/><h3>Your routine starts here</h3><p>Use the Generate a routine button above to create your personalised morning and evening steps.</p></div>}
        </section>}

        {page==="history" && <section className="panel history-page"><div className="panel-heading"><div><span className="eyebrow">YOUR SAVED RESULTS</span><h2>Assessment history</h2></div><button className="button button-outline" onClick={loadHistory}>Refresh</button></div>{history.length===0?<div className="empty-state"><History size={30}/><h3>No assessments yet</h3><p>Products you assess will appear here.</p><button className="button button-dark" onClick={()=>go("assess")}>Find a product</button></div>:history.map(item=><div className="history-row" key={item.id}><div><strong>{item.product_name}</strong><small>{item.brand} · {item.product_type} · {new Date(item.created_at).toLocaleDateString()}</small><span className={`status-pill ${historyResultTone(item)}`}>{friendlyHistoryLabel(item)}</span></div><div className="history-actions"><button className="subtle-link" onClick={()=>openHistoryItem(item.id)}>View result <ArrowUpRight size={15}/></button><button className="delete-link" onClick={()=>deleteHistoryItem(item.id)} aria-label="Delete assessment"><X size={17}/></button></div></div>)}
          {historyDetail && (() => {
            const savedResult = historyDetail.result_json || historyDetail;
            const savedExplanation = savedResult.customer_explanation || {};
            const savedAllergenCheck = savedResult.personal_allergen_check || {};
            return <div className="history-detail saved-assessment-detail">
              <span className="eyebrow">SAVED ASSESSMENT</span>
              <div className={`result-banner ${resultTone(savedResult)}`}>
                <div><span className="result-kicker">ASSESSMENT</span><h2>{friendlyLabel(savedResult)}</h2></div>
                <span className="result-symbol">{savedResult.predicted_label === "suitable_under_available_evidence" ? <Check/> : savedResult.predicted_label === "caution" ? <ShieldAlert/> : <CircleHelp/>}</span>
              </div>
              <h3>{historyDetail.product_name}</h3>
              <p className="muted">{historyDetail.brand} · {historyDetail.product_type}</p>
              <div className="explanation-block customer-explanation">
                <h4>{savedExplanation.heading || "Why this result?"}</h4>
                <p>{savedExplanation.intro || savedResult.generated_explanation || explainResult(savedResult)}</p>
                {savedExplanation.reasons?.length > 0 &&
                  <ul className="customer-reasons">{savedExplanation.reasons.map((reason, i) => <li key={i}>{reason}</li>)}</ul>}
                {savedExplanation.ingredient_references?.length > 0 &&
                  <div className="ingredient-reference-list"><strong>Ingredients with supporting references</strong><div>{savedExplanation.ingredient_references.map(name => <span key={name}>{name}</span>)}</div></div>}
                <small>{savedExplanation.model_note || savedResult.note || "The explanation reflects available ingredient data and model signals, not clinical proof."}</small>
              </div>
              {savedAllergenCheck && Boolean(savedAllergenCheck.notice || savedAllergenCheck.conflicts?.length || savedAllergenCheck.unresolved?.length) &&
                <div className={"allergen-box " + (savedAllergenCheck.conflicts?.length ? "allergen-danger" : "")}>
                  <div><ShieldAlert size={19}/><strong>{savedAllergenCheck.conflicts?.length ? "Personal allergen match identified" : "Personal allergen check"}</strong></div>
                  <p>{savedAllergenCheck.notice || "Review the product label against your declared allergens."}</p>
                  {savedAllergenCheck.conflicts?.length > 0 && <ul>{savedAllergenCheck.conflicts.map((item, i) => <li key={i}>{typeof item === "string" ? item : JSON.stringify(item)}</li>)}</ul>}
                  {savedAllergenCheck.unresolved?.length > 0 && <small>Could not confidently check: {savedAllergenCheck.unresolved.join(", ")}</small>}
                </div>}
              <button className="button button-outline" onClick={() => setHistoryDetail(null)}>Close details</button>
            </div>;
          })()}
        </section>}
        <footer className="workspace-footer">ClevaSkin · Skincare decisions, made clearer. <span>Informational guidance, not medical advice.</span></footer>
      </main>
    </div>
  );
}
