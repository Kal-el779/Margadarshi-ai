"use client";

import {
  ArrowDown,
  ArrowUp,
  BarChart3,
  Bot,
  BriefcaseBusiness,
  Check,
  ChevronDown,
  Copy,
  FileText,
  MessageCircle,
  MoreHorizontal,
  Paperclip,
  Plus,
  Search,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X,
} from "lucide-react";
import {
  type ChangeEvent,
  type FormEvent,
  type ReactNode,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

type Feedback = "happy" | "neutral" | "not_happy";
type SentimentSource = "human_provided" | "ai_evaluated";

type StageUsage = {
  stage: string;
  input_tokens: number;
  output_tokens: number;
  cost_usd?: number | null;
};

type Job = {
  title: string;
  company?: string;
  location?: string;
  url: string;
  match_score?: number;
  match_reason?: string | null;
  matching_skills?: string[] | null;
  missing_skills?: string[] | null;
};

type ChatMessage = {
  id: string;
  role: "assistant" | "user";
  content: string;
  createdAt: string;
  inputTokens?: number;
  outputTokens?: number;
  estimatedCostUsd?: number | null;
  stageUsage?: StageUsage[];
  category?: string;
  feedback?: Feedback;
  sentiment?: Feedback;
  sentimentSource?: SentimentSource;
  attachment?: { name: string; size: number };
  jobs?: Job[];
};

type Conversation = {
  id: string;
  title: string;
  updatedAt: string;
  messages: ChatMessage[];
};

type AnalyticsPageProps = {
  conversations: Conversation[];
  onBack: () => void;
};

const STORAGE_KEY = "alumnx-agent-conversations-v1";
const SESSION_KEY = "alumnx-session-id-v1";
const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

function getSessionId(): string {
  try {
    const existing = window.localStorage.getItem(SESSION_KEY);
    if (existing) return existing;
    const created = crypto.randomUUID();
    window.localStorage.setItem(SESSION_KEY, created);
    return created;
  } catch {
    return "default";
  }
}
const MAX_FILE_SIZE = 10 * 1024 * 1024;
const INITIAL_MESSAGE: ChatMessage = {
  id: "welcome",
  role: "assistant",
  content:
    "Hey there! I'm your Alumnx AI copilot. Ask me about our programs and cohorts, or share your resume to explore matching opportunities.",
  createdAt: "2026-12-30T00:00:00.000Z",
};
const BOOTSTRAP_CONVERSATION: Conversation = {
  id: "bootstrap",
  title: "New conversation",
  updatedAt: INITIAL_MESSAGE.createdAt,
  messages: [INITIAL_MESSAGE],
};

function createConversation(): Conversation {
  const now = new Date().toISOString();
  return {
    id: crypto.randomUUID(),
    title: "New conversation",
    updatedAt: now,
    messages: [{ ...INITIAL_MESSAGE, id: crypto.randomUUID(), createdAt: now }],
  };
}

function formatTime(value: string) {
  return new Intl.DateTimeFormat("en", {
    hour: "numeric",
    minute: "2-digit",
  }).format(new Date(value));
}

function formatListDate(value: string) {
  const date = new Date(value);
  const today = new Date();
  if (date.toDateString() === today.toDateString()) return formatTime(value);
  return new Intl.DateTimeFormat("en", {
    month: "short",
    day: "numeric",
  }).format(date);
}

function formatTokens(value: number) {
  return new Intl.NumberFormat("en", { notation: "compact" }).format(value);
}

function formatDateDivider(isoDate?: string): string {
  if (!isoDate) return "Today";
  const date = new Date(isoDate);
  if (Number.isNaN(date.getTime())) return "Today";
  const now = new Date();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const target = new Date(date.getFullYear(), date.getMonth(), date.getDate());
  const diffDays = Math.round((today.getTime() - target.getTime()) / 86_400_000);
  if (diffDays === 0) return "Today";
  if (diffDays === 1) return "Yesterday";
  return date.toLocaleDateString([], { month: "short", day: "numeric", year: "numeric" });
}

function getFollowUpChips(lastMessage?: ChatMessage): string[] {
  if (!lastMessage || lastMessage.role !== "assistant" || lastMessage.id === "welcome") {
    return [];
  }
  if (lastMessage.jobs && lastMessage.jobs.length > 0) {
    return [
      "Which role fits me best?",
      "What skills am I missing?",
      "What programs does Alumnx offer?",
    ];
  }
  if (
    lastMessage.category === "Programs & Courses" ||
    lastMessage.category === "Fees & Admissions"
  ) {
    return [
      "Share alumni success stories",
      "Find AI Engineer jobs",
      "How do cohorts work?",
    ];
  }
  return [
    "What programs does Alumnx offer?",
    "Find AI Engineer jobs",
    "Share alumni success stories",
  ];
}

function getErrorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong.";
}

function responseMessage(payload: unknown, fallback: string) {
  if (
    payload &&
    typeof payload === "object" &&
    "detail" in payload &&
    typeof payload.detail === "string"
  ) {
    return payload.detail;
  }
  return fallback;
}

export function Workspace() {
  const [conversations, setConversations] = useState<Conversation[]>([
    BOOTSTRAP_CONVERSATION,
  ]);
  const [activeId, setActiveId] = useState(BOOTSTRAP_CONVERSATION.id);
  const [activeView, setActiveView] = useState<"chat" | "analytics">("chat");
  const [query, setQuery] = useState("");
  const [draft, setDraft] = useState("");
  const [sending, setSending] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [hydrated, setHydrated] = useState(false);
  const [backendLive, setBackendLive] = useState(false);
  const [sidebarMenuOpen, setSidebarMenuOpen] = useState(false);
  const [headerMenuOpen, setHeaderMenuOpen] = useState(false);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const [showScrollButton, setShowScrollButton] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let active = true;
    async function checkHealth() {
      try {
        const healthRes = await fetch(`${API_URL}/api/status`);
        if (active && healthRes.ok) {
          setBackendLive(true);
          return true;
        }
      } catch {
        // Ignore transient cold-start error
      }
      return false;
    }

    async function hydrate() {
      const ok = await checkHealth();
      if (!ok && active) {
        setTimeout(() => {
          if (active) void checkHealth();
        }, 4000);
      }

      try {
        const res = await fetch(`${API_URL}/api/conversations`, {
          headers: { "X-Session-Id": getSessionId() },
        });
        if (res.ok) {
          const remote = (await res.json()) as Conversation[];
          if (active && Array.isArray(remote) && remote.length > 0) {
            setConversations(remote);
            setActiveId(remote[0].id);
            setHydrated(true);
            return;
          }
        }
      } catch {
        // Fall back to localStorage when backend is unreachable
      }

      try {
        const saved = window.localStorage.getItem(STORAGE_KEY);
        if (saved) {
          const parsed = JSON.parse(saved) as Conversation[];
          if (active && Array.isArray(parsed) && parsed.length > 0) {
            setConversations(parsed);
            setActiveId(parsed[0].id);
            setHydrated(true);
            return;
          }
        }
      } catch (error) {
        console.error("Could not restore saved conversations.", error);
      }

      if (active) {
        const initial = createConversation();
        setConversations([initial]);
        setActiveId(initial.id);
        setHydrated(true);
      }
    }
    void hydrate();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (hydrated) {
      try {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations));
      } catch (error) {
        console.error("Could not save conversations in this browser.", error);
      }
    }
  }, [conversations, hydrated]);

  useEffect(() => {
    if (!sidebarMenuOpen && !headerMenuOpen && !profileMenuOpen) return;
    function handleOutsideClick(event: MouseEvent) {
      const target = event.target as HTMLElement | null;
      if (!target?.closest(".menu-anchor")) {
        setSidebarMenuOpen(false);
        setHeaderMenuOpen(false);
        setProfileMenuOpen(false);
      }
    }
    function handleEscape(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setSidebarMenuOpen(false);
        setHeaderMenuOpen(false);
        setProfileMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", handleOutsideClick);
    document.addEventListener("keydown", handleEscape);
    return () => {
      document.removeEventListener("mousedown", handleOutsideClick);
      document.removeEventListener("keydown", handleEscape);
    };
  }, [sidebarMenuOpen, headerMenuOpen, profileMenuOpen]);

  const activeConversation = conversations.find((item) => item.id === activeId);
  const activeMessageCount = activeConversation?.messages.length;
  const lastMessage =
    activeConversation?.messages[activeConversation.messages.length - 1];
  const followUpChips =
    !sending && !uploading ? getFollowUpChips(lastMessage) : [];
  const visibleConversations = conversations.filter((item) =>
    item.title.toLowerCase().includes(query.toLowerCase()),
  );

  useEffect(() => {
    if (activeMessageCount == null) return;
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [activeMessageCount, activeId, sending]);

  function updateConversation(
    conversationId: string,
    update: (conversation: Conversation) => Conversation,
  ) {
    setConversations((current) =>
      current.map((conversation) =>
        conversation.id === conversationId ? update(conversation) : conversation,
      ),
    );
  }

  function startConversation() {
    if (!hydrated) return;
    const next = createConversation();
    setConversations((current) => [next, ...current]);
    setActiveId(next.id);
    setActiveView("chat");
    setDraft("");
  }

  function deleteConversation(conversationId: string) {
    if (!hydrated) return;
    setConversations((current) => {
      const remaining = current.filter((item) => item.id !== conversationId);
      if (remaining.length === 0) {
        const fresh = createConversation();
        setActiveId(fresh.id);
        return [fresh];
      }
      if (activeId === conversationId) {
        setActiveId(remaining[0].id);
      }
      return remaining;
    });
    void fetch(`${API_URL}/api/conversations/${conversationId}`, {
      method: "DELETE",
      headers: { "X-Session-Id": getSessionId() },
    }).catch(() => {});
  }

  async function sendMessage(
    event?: FormEvent<HTMLFormElement>,
    messageOverride?: string,
  ) {
    event?.preventDefault();
    const content = (messageOverride ?? draft).trim();
    if (!hydrated || !content || sending || uploading || !activeConversation) return;

    const conversationId = activeConversation.id;
    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content,
      createdAt: new Date().toISOString(),
    };
    const firstUserMessage = !activeConversation.messages.some(
      (message) => message.role === "user",
    );

    updateConversation(conversationId, (conversation) => ({
      ...conversation,
      title: firstUserMessage
        ? content.length > 36
          ? `${content.slice(0, 36)}…`
          : content
        : conversation.title,
      updatedAt: userMessage.createdAt,
      messages: [...conversation.messages, userMessage],
    }));
    setDraft("");
    setSending(true);

    try {
      const response = await fetch(`${API_URL}/api/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Session-Id": getSessionId(),
        },
        body: JSON.stringify({
          conversation_id: conversationId,
          message: content,
          history: activeConversation.messages
            .filter(
              (message) =>
                message.id !== "welcome" && message.content.trim().length > 0,
            )
            .slice(-20)
            .map(({ role, content: text }) => ({
              role,
              content: text.trim().slice(0, 2000),
            })),
        }),
      });
      const payload = (await response.json()) as {
        message_id?: string;
        answer?: string;
        input_tokens?: number;
        output_tokens?: number;
        estimated_cost_usd?: number | null;
        category?: string;
        sentiment?: Feedback;
        jobs?: Job[] | null;
        stage_usage?: StageUsage[] | null;
      };
      if (!response.ok) {
        throw new Error(responseMessage(payload, "The agent couldn't answer."));
      }
      setBackendLive(true);

      const assistantMessage: ChatMessage = {
        id: payload.message_id ?? crypto.randomUUID(),
        role: "assistant",
        content: payload.answer ?? "I couldn't generate a response.",
        createdAt: new Date().toISOString(),
        inputTokens: payload.input_tokens,
        outputTokens: payload.output_tokens,
        estimatedCostUsd: payload.estimated_cost_usd,
        stageUsage: payload.stage_usage ?? undefined,
        category: payload.category,
        sentiment: payload.sentiment,
        sentimentSource: payload.sentiment ? "ai_evaluated" : undefined,
        jobs: payload.jobs ?? undefined,
      };
      updateConversation(conversationId, (conversation) => ({
        ...conversation,
        updatedAt: assistantMessage.createdAt,
        messages: [...conversation.messages, assistantMessage],
      }));
    } catch (error) {
      const assistantMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: `I couldn't reach the Alumnx agent service. ${getErrorMessage(error)} Make sure the backend is running, then try again.`,
        createdAt: new Date().toISOString(),
      };
      updateConversation(conversationId, (conversation) => ({
        ...conversation,
        messages: [...conversation.messages, assistantMessage],
      }));
    } finally {
      setSending(false);
    }
  }

  async function uploadResume(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!hydrated || !file || uploading || !activeConversation) return;
    const extension = file.name.split(".").pop()?.toLowerCase();
    if (!extension || !["pdf", "doc", "docx"].includes(extension)) {
      window.alert("Please upload a PDF or Word document.");
      return;
    }
    if (file.size > MAX_FILE_SIZE) {
      window.alert("Please choose a file smaller than 10 MB.");
      return;
    }

    const conversationId = activeConversation.id;
    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: "I'd like recommendations based on my resume.",
      createdAt: new Date().toISOString(),
      attachment: { name: file.name, size: file.size },
    };
    updateConversation(conversationId, (conversation) => ({
      ...conversation,
      title: conversation.title === "New conversation" ? "Resume review" : conversation.title,
      updatedAt: userMessage.createdAt,
      messages: [...conversation.messages, userMessage],
    }));
    setUploading(true);

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("conversation_id", conversationId);
      const response = await fetch(`${API_URL}/api/resume`, {
        method: "POST",
        headers: { "X-Session-Id": getSessionId() },
        body: formData,
      });
      const payload = (await response.json()) as {
        message_id?: string;
        detail?: string;
        summary?: string;
        jobs?: Job[];
        input_tokens?: number;
        output_tokens?: number;
        estimated_cost_usd?: number | null;
        stage_usage?: StageUsage[] | null;
      };
      if (!response.ok) {
        throw new Error(responseMessage(payload, "Resume matching isn't available yet."));
      }
      setBackendLive(true);

      const assistantMessage: ChatMessage = {
        id: payload.message_id ?? crypto.randomUUID(),
        role: "assistant",
        content: payload.summary ?? "I reviewed the resume and found these possible matches.",
        createdAt: new Date().toISOString(),
        jobs: payload.jobs ?? [],
        inputTokens: payload.input_tokens,
        outputTokens: payload.output_tokens,
        estimatedCostUsd: payload.estimated_cost_usd,
        stageUsage: payload.stage_usage ?? undefined,
      };
      updateConversation(conversationId, (conversation) => ({
        ...conversation,
        messages: [...conversation.messages, assistantMessage],
      }));
    } catch (error) {
      const assistantMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: getErrorMessage(error),
        createdAt: new Date().toISOString(),
      };
      updateConversation(conversationId, (conversation) => ({
        ...conversation,
        messages: [...conversation.messages, assistantMessage],
      }));
    } finally {
      setUploading(false);
    }
  }

  function addFeedback(messageId: string, feedback: Feedback) {
    if (!hydrated || !activeConversation) return;
    updateConversation(activeConversation.id, (conversation) => ({
      ...conversation,
      messages: conversation.messages.map((message) =>
        message.id === messageId
          ? {
              ...message,
              feedback,
              sentiment: feedback,
              sentimentSource: "human_provided",
            }
          : message,
      ),
    }));
    void fetch(`${API_URL}/api/messages/${messageId}/feedback`, {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        "X-Session-Id": getSessionId(),
      },
      body: JSON.stringify({ feedback }),
    }).catch(() => {});
  }

  function handleScroll() {
    const element = scrollRef.current;
    if (!element) return;
    setShowScrollButton(
      element.scrollHeight - element.scrollTop - element.clientHeight > 280,
    );
  }

  const sendSuggestion = (value: string) => {
    void sendMessage(undefined, value);
  };

  if (activeView === "analytics") {
    return (
      <AnalyticsPage
        conversations={conversations}
        onBack={() => setActiveView("chat")}
      />
    );
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-mark"><Sparkles size={19} strokeWidth={2.2} /></div>
          <div className="brand-copy">
            <strong>margadarshi<span>.ai</span></strong>
            <small>ALUMNX CAREER COPILOT</small>
          </div>
        </div>

        <button className="new-chat-button" onClick={startConversation}>
          <Plus size={17} />
          <span>New conversation</span>
          <span className="shortcut">⌘ K</span>
        </button>

        <div className="sidebar-section-heading">
          <span>YOUR CHATS</span>
          <div className="menu-anchor">
            <button
              type="button"
              className="icon-button sidebar-more"
              aria-label="More chat options"
              aria-expanded={sidebarMenuOpen}
              onClick={() => {
                setSidebarMenuOpen((open) => !open);
                setHeaderMenuOpen(false);
              }}
            >
              <MoreHorizontal size={18} />
            </button>
            {sidebarMenuOpen && (
              <div className="dropdown-menu" role="menu">
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    startConversation();
                    setSidebarMenuOpen(false);
                  }}
                >
                  New conversation
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setQuery("");
                    setSidebarMenuOpen(false);
                  }}
                >
                  Clear search
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setActiveView("analytics");
                    setSidebarMenuOpen(false);
                  }}
                >
                  View analytics
                </button>
              </div>
            )}
          </div>
        </div>
        <label className="search-field">
          <Search size={15} />
          <input
            id="conversation-search"
            name="conversation-search"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Search conversations"
          />
          {query && (
            <button type="button" className="icon-button search-clear" onClick={() => setQuery("")} aria-label="Clear search">
              <X size={14} />
            </button>
          )}
        </label>

        <nav className="conversation-list" aria-label="Conversations">
          {visibleConversations.length === 0 && (
            <p className="empty-sidebar">No conversations found.</p>
          )}
          {visibleConversations.map((conversation) => (
            <div
              key={conversation.id}
              className={`conversation-row ${conversation.id === activeId ? "selected" : ""}`}
            >
              <button
                type="button"
                className={`conversation-item ${conversation.id === activeId ? "selected" : ""}`}
                onClick={() => setActiveId(conversation.id)}
              >
                <MessageCircle size={16} />
                <span className="conversation-title">{conversation.title}</span>
                <time>{hydrated ? formatListDate(conversation.updatedAt) : "…"}</time>
              </button>
              <button
                type="button"
                className="icon-button conversation-delete"
                aria-label={`Delete ${conversation.title}`}
                title="Delete conversation"
                onClick={() => deleteConversation(conversation.id)}
              >
                <Trash2 size={14} />
              </button>
            </div>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <button className="nav-item" onClick={() => setActiveView("analytics")}>
            <BarChart3 size={17} />
            <span>Analytics</span>
            <span className="nav-arrow"><ArrowUp size={13} /></span>
          </button>
          <div className="menu-anchor">
            <button
              type="button"
              className="user-profile"
              aria-expanded={profileMenuOpen}
              onClick={() => {
                setProfileMenuOpen((open) => !open);
                setSidebarMenuOpen(false);
                setHeaderMenuOpen(false);
              }}
            >
              <div className="avatar">A</div>
              <div className="profile-copy">
                <strong>Alumnx community</strong>
                <span>Talent explorer</span>
              </div>
              <ChevronDown size={16} className="profile-chevron" />
            </button>
            {profileMenuOpen && (
              <div className="dropdown-menu dropdown-up" role="menu">
                <a
                  href="https://alumnx.com/jobs"
                  target="_blank"
                  rel="noreferrer"
                  role="menuitem"
                  onClick={() => setProfileMenuOpen(false)}
                >
                  Alumnx Jobs portal
                </a>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setActiveView("analytics");
                    setProfileMenuOpen(false);
                  }}
                >
                  Open analytics
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    startConversation();
                    setProfileMenuOpen(false);
                  }}
                >
                  New conversation
                </button>
              </div>
            )}
          </div>
        </div>
      </aside>

      <section className="main-panel">
        <header className="chat-header">
          <div className="chat-header-title">
            <div className="mobile-brand"><span className="brand-mark"><Sparkles size={17} /></span>margadarshi.ai</div>
            <div className="header-bot-icon"><Bot size={18} /></div>
            <div>
              <h1>Margadarshi AI</h1>
              <p>
                <span className="status-dot" />{" "}
                {uploading
                  ? "Reviewing resume…"
                  : sending
                    ? "Typing…"
                    : "Online · Career Mentor for Alumnx"}
              </p>
            </div>
          </div>
          <div className="header-actions">
            <span className={backendLive ? "grounded-badge" : "grounded-badge pending"}>
              <span /> {backendLive ? "Knowledge Base live" : "Backend offline"}
            </span>
            <div className="menu-anchor">
              <button
                type="button"
                className="icon-button header-more"
                aria-label="More options"
                aria-expanded={headerMenuOpen}
                onClick={() => {
                  setHeaderMenuOpen((open) => !open);
                  setSidebarMenuOpen(false);
                }}
              >
                <MoreHorizontal size={20} />
              </button>
              {headerMenuOpen && (
                <div className="dropdown-menu" role="menu">
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      fileInputRef.current?.click();
                      setHeaderMenuOpen(false);
                    }}
                  >
                    Upload resume
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      setActiveView("analytics");
                      setHeaderMenuOpen(false);
                    }}
                  >
                    Open analytics
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    onClick={() => {
                      startConversation();
                      setHeaderMenuOpen(false);
                    }}
                  >
                    New conversation
                  </button>
                </div>
              )}
            </div>
            <button className="mobile-analytics icon-button" onClick={() => setActiveView("analytics")} aria-label="Open analytics">
              <BarChart3 size={18} />
            </button>
          </div>
        </header>

        <div className="conversation-scroll" ref={scrollRef} onScroll={handleScroll}>
          <div className="message-column">
            <div className="date-divider">
              <span>{hydrated ? formatDateDivider(activeConversation?.updatedAt) : "Today"}</span>
            </div>
            {activeConversation?.messages.map((message) => (
              <MessageBubble
                key={message.id}
                message={message}
                onFeedback={addFeedback}
              />
            ))}
            {(sending || uploading) && (
              <div className="assistant-row">
                <div className="assistant-avatar"><Sparkles size={15} /></div>
                <div className="typing-indicator" aria-label={uploading ? "Analyzing resume" : "Margadarshi is typing"}>
                  <span /><span /><span />
                  <small>
                    {uploading
                      ? "Reviewing your resume & matching Alumnx jobs…"
                      : "Margadarshi is typing…"}
                  </small>
                </div>
              </div>
            )}
            {followUpChips.length > 0 && (
              <div className="followup-chips">
                {followUpChips.map((chip) => (
                  <button
                    key={chip}
                    type="button"
                    onClick={() => sendSuggestion(chip)}
                  >
                    {chip}
                  </button>
                ))}
              </div>
            )}
            {activeConversation?.messages.length === 1 && (
              <div className="suggestion-area">
                <p>A few things you can ask</p>
                <div className="suggestion-grid">
                  <button onClick={() => sendSuggestion("What programs does Alumnx AI Labs offer?")}>
                    <span className="suggestion-icon mint"><Sparkles size={15} /></span>
                    <span>Explore programs <ArrowUp size={13} /></span>
                  </button>
                  <button onClick={() => sendSuggestion("Tell me about the latest cohort.")}>
                    <span className="suggestion-icon lavender"><MessageCircle size={15} /></span>
                    <span>Discover cohorts <ArrowUp size={13} /></span>
                  </button>
                  <button onClick={() => fileInputRef.current?.click()}>
                    <span className="suggestion-icon peach"><BriefcaseBusiness size={15} /></span>
                    <span>Find a role for me <ArrowUp size={13} /></span>
                  </button>
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
          {showScrollButton && (
            <button className="scroll-bottom-button" onClick={() => bottomRef.current?.scrollIntoView({ behavior: "smooth" })} aria-label="Scroll to latest message">
              <ArrowDown size={17} />
            </button>
          )}
        </div>

        <div className="composer-wrap">
          <form className="composer" onSubmit={(event) => void sendMessage(event)}>
            <button type="button" className="attach-button" onClick={() => fileInputRef.current?.click()} aria-label="Upload resume" title="Upload a resume">
              {uploading ? <span className="tiny-spinner" /> : <Paperclip size={19} />}
            </button>
            <input
              id="resume-upload-input"
              name="resume"
              ref={fileInputRef}
              type="file"
              accept=".pdf,.doc,.docx,application/pdf,application/msword,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
              className="visually-hidden"
              onChange={(event) => void uploadResume(event)}
            />
            <textarea
              id="chat-message-input"
              name="message"
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  void sendMessage();
                }
              }}
              placeholder="Ask anything about Alumnx…"
              rows={1}
              aria-label="Message"
            />
            <button
              type="submit"
              className="send-button"
              disabled={!draft.trim() || sending || uploading}
              aria-label="Send message"
            >
              <ArrowUp size={17} strokeWidth={2.4} />
            </button>
          </form>
          <p className="composer-note">
            <FileText size={12} /> AI can make mistakes. Answers are based on Alumnx&apos;s Knowledge Base.
            <span> · </span>
            <button onClick={() => fileInputRef.current?.click()}>Upload a resume</button>
          </p>
        </div>
      </section>
    </main>
  );
}

function renderInlineMarkdown(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g);
  return parts.map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={index}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={index} className="inline-code">{part.slice(1, -1)}</code>;
    }
    if (part.startsWith("*") && part.endsWith("*") && part.length > 2) {
      return <em key={index}>{part.slice(1, -1)}</em>;
    }
    return part;
  });
}

function FormattedMessage({ content }: { content: string }) {
  const lines = content.split(/\r?\n/);
  const blocks: ReactNode[] = [];
  let listItems: string[] = [];

  const flushList = (keyPrefix: number) => {
    if (listItems.length === 0) return;
    blocks.push(
      <ul key={`list-${keyPrefix}`} className="formatted-list">
        {listItems.map((item, idx) => (
          <li key={idx}>{renderInlineMarkdown(item)}</li>
        ))}
      </ul>,
    );
    listItems = [];
  };

  lines.forEach((rawLine, index) => {
    const trimmed = rawLine.trim();
    const bulletMatch = trimmed.match(/^(?:[-*•]|\d+\.)\s+(.*)$/);
    if (bulletMatch) {
      listItems.push(bulletMatch[1]);
      return;
    }
    flushList(index);
    if (trimmed) {
      blocks.push(<p key={`p-${index}`}>{renderInlineMarkdown(trimmed)}</p>);
    }
  });
  flushList(lines.length);

  return <div className="formatted-content">{blocks}</div>;
}

function MessageBubble({
  message,
  onFeedback,
}: {
  message: ChatMessage;
  onFeedback: (messageId: string, feedback: Feedback) => void;
}) {
  const isUser = message.role === "user";
  const [copied, setCopied] = useState(false);

  function copyContent() {
    if (!message.content) return;
    void navigator.clipboard?.writeText(message.content).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  }
  const feedbackOptions: { value: Feedback; label: string; icon: typeof ThumbsUp }[] = [
    { value: "happy", label: "Helpful", icon: ThumbsUp },
    { value: "neutral", label: "Neutral", icon: MessageCircle },
    { value: "not_happy", label: "Not helpful", icon: ThumbsDown },
  ];

  return (
    <article className={`message-row ${isUser ? "user-row" : "assistant-row"}`}>
      {!isUser && <div className="assistant-avatar"><Sparkles size={15} /></div>}
      <div className="message-body">
        {!isUser && <span className="message-author">Margadarshi AI {message.id !== "welcome" && <><span>·</span> {formatTime(message.createdAt)}</>}</span>}
        <div className={`message-bubble ${isUser ? "user-bubble" : "assistant-bubble"}`}>
          {message.attachment && (
            <div className="attachment-card">
              <span className="file-icon"><FileText size={18} /></span>
              <span><strong>{message.attachment.name}</strong><small>{(message.attachment.size / 1024 / 1024).toFixed(1)} MB · Resume</small></span>
              <Check size={16} className="file-check" />
            </div>
          )}
          {message.content && <FormattedMessage content={message.content} />}
          {message.jobs && message.jobs.length > 0 && (
            <div className="job-list">
              {message.jobs.map((job, index) => (
                <a className="job-card" key={`${job.url}-${index}`} href={job.url} target="_blank" rel="noreferrer">
                  <span className="job-card-icon"><BriefcaseBusiness size={16} /></span>
                  <span className="job-card-details">
                    <strong>{job.title}</strong>
                    <small>{[job.company, job.location].filter(Boolean).join(" · ")}</small>
                    {job.match_reason && <span className="job-match-reason">{job.match_reason}</span>}
                    {((job.matching_skills && job.matching_skills.length > 0) ||
                      (job.missing_skills && job.missing_skills.length > 0)) && (
                      <span className="job-skill-tags">
                        {job.matching_skills?.map((skill) => (
                          <span key={`match-${skill}`} className="skill-tag match">+{skill}</span>
                        ))}
                        {job.missing_skills?.map((skill) => (
                          <span key={`miss-${skill}`} className="skill-tag gap">-{skill}</span>
                        ))}
                      </span>
                    )}
                  </span>
                  {job.match_score != null && <span className="match-score">{Math.round(job.match_score)}% match</span>}
                  <ArrowUp size={14} className="job-link-icon" />
                </a>
              ))}
            </div>
          )}
        </div>
        {isUser ? (
          <span className="message-time user-message-time">{formatTime(message.createdAt)} <Check size={13} /></span>
        ) : (
          <div className="message-tools">
            {message.id !== "welcome" && <span className="message-time">{formatTime(message.createdAt)}</span>}
            {message.inputTokens != null && message.outputTokens != null && (
              <span
                className="usage-chip"
                title={
                  message.stageUsage && message.stageUsage.length > 0
                    ? message.stageUsage
                        .map(
                          (s) =>
                            `${s.stage}: ${s.input_tokens + s.output_tokens} tok`,
                        )
                        .join(" · ")
                    : undefined
                }
              >
                {formatTokens(message.inputTokens + message.outputTokens)} tok
                {message.estimatedCostUsd != null
                  ? ` · $${message.estimatedCostUsd.toFixed(4)}`
                  : ""}
              </span>
            )}
            {message.id !== "welcome" && message.content && (
              <button
                type="button"
                className="copy-button"
                title="Copy reply"
                aria-label="Copy reply"
                onClick={copyContent}
              >
                {copied ? <Check size={12} /> : <Copy size={12} />}
              </button>
            )}
            {message.sentimentSource === "human_provided" && (
              <span className="feedback-saved"><Check size={11} /> Feedback saved</span>
            )}
            <div className="feedback-actions" aria-label="Rate this response">
              {feedbackOptions.map(({ value, label, icon: Icon }) => (
                <button
                  key={value}
                  className={message.feedback === value ? "rated" : ""}
                  title={label}
                  aria-label={label}
                  aria-pressed={message.feedback === value}
                  onClick={() => onFeedback(message.id, value)}
                >
                  <Icon size={14} />
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
      {isUser && <div className="user-avatar">Y</div>}
    </article>
  );
}

function AnalyticsPage({ conversations, onBack }: AnalyticsPageProps) {
  const analytics = useMemo(() => {
    const assistantMessages = conversations.flatMap((conversation) =>
      conversation.messages.filter((message) => message.role === "assistant"),
    );
    const rated = assistantMessages.filter((message) => message.sentiment);
    const inputTokens = assistantMessages.reduce(
      (total, message) => total + (message.inputTokens ?? 0),
      0,
    );
    const outputTokens = assistantMessages.reduce(
      (total, message) => total + (message.outputTokens ?? 0),
      0,
    );
    const totalTokens = inputTokens + outputTokens;
    const totalCost = assistantMessages.reduce(
      (total, message) => total + (message.estimatedCostUsd ?? 0),
      0,
    );
    const categories = new Map<string, number>();
    assistantMessages.forEach((message) => {
      if (!message.category) return;
      const category = message.category;
      categories.set(category, (categories.get(category) ?? 0) + 1);
    });
    const categoryRows = [...categories.entries()]
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5);
    const human = rated.filter((message) => message.sentimentSource === "human_provided");
    const ai = rated.filter((message) => message.sentimentSource === "ai_evaluated");
    const stages = new Map<string, { tokens: number; cost: number }>();
    assistantMessages.forEach((message) => {
      message.stageUsage?.forEach((entry) => {
        const prev = stages.get(entry.stage) ?? { tokens: 0, cost: 0 };
        stages.set(entry.stage, {
          tokens: prev.tokens + entry.input_tokens + entry.output_tokens,
          cost: prev.cost + (entry.cost_usd ?? 0),
        });
      });
    });
    const stageRows = [...stages.entries()].sort((a, b) => b[1].tokens - a[1].tokens);
    return {
      assistantMessages,
      rated,
      inputTokens,
      outputTokens,
      totalTokens,
      totalCost,
      categoryRows,
      human,
      ai,
      stageRows,
    };
  }, [conversations]);

  const sentiments: { value: Feedback; label: string; color: string }[] = [
    { value: "happy", label: "Happy", color: "var(--green)" },
    { value: "neutral", label: "Neutral", color: "var(--amber)" },
    { value: "not_happy", label: "Not happy", color: "var(--rose)" },
  ];
  const maxCategory = Math.max(1, ...analytics.categoryRows.map(([, count]) => count));

  return (
    <main className="analytics-page">
      <header className="analytics-header">
        <div className="analytics-brand">
          <span className="brand-mark"><Sparkles size={18} /></span>
          <strong>margadarshi<span>.ai</span></strong>
        </div>
        <button className="back-to-chat" onClick={onBack}><MessageCircle size={16} /> Back to chat</button>
      </header>
      <section className="analytics-content">
        <div className="analytics-title-row">
          <div>
            <span className="eyebrow">OVERVIEW</span>
            <h1>Agent analytics</h1>
            <p>Conversation activity, feedback, and estimated usage at a glance.</p>
          </div>
          <span className="period-pill"><span /> All conversations</span>
        </div>
        <div className="metric-grid">
          <MetricCard icon={<MessageCircle size={17} />} label="Conversations" value={conversations.length.toLocaleString()} note="Saved in this browser" tint="mint" />
          <MetricCard icon={<Sparkles size={17} />} label="Assistant messages" value={analytics.assistantMessages.length.toLocaleString()} note="Across all conversations" tint="lavender" />
          <MetricCard icon={<ArrowDown size={17} />} label="Estimated tokens" value={formatTokens(analytics.totalTokens)} note="Input + output" tint="peach" />
          <MetricCard icon={<span className="dollar-icon">$</span>} label="Estimated cost" value={analytics.totalCost > 0 ? `$${analytics.totalCost.toFixed(4)}` : "—"} note={analytics.totalCost > 0 ? "Provider-reported estimate" : "Available when AI is connected"} tint="blue" />
        </div>

        <div className="analytics-grid">
          <section className="dashboard-card question-card">
            <div className="card-heading">
              <div><h2>Question categories</h2><p>What people are asking the assistant</p></div>
              <span className="card-heading-icon"><BarChart3 size={17} /></span>
            </div>
            {analytics.categoryRows.length === 0 ? (
              <EmptyAnalytics message="Categories will appear after the agent is connected and conversations are analyzed." />
            ) : (
              <div className="category-list">
                {analytics.categoryRows.map(([category, count]) => (
                  <div className="category-row" key={category}>
                    <div className="category-label"><span>{category}</span><b>{count}</b></div>
                    <div className="bar-track"><span style={{ width: `${(count / maxCategory) * 100}%` }} /></div>
                  </div>
                ))}
              </div>
            )}
            <div className="card-footnote"><span className="legend-dot blue-dot" /> Agent classifications appear after setup</div>
          </section>

          <section className="dashboard-card sentiment-card">
            <div className="card-heading">
              <div><h2>User sentiment</h2><p>Feedback about assistant responses</p></div>
              <span className="card-heading-icon sentiment-icon"><MessageCircle size={17} /></span>
            </div>
            {analytics.rated.length === 0 ? (
              <EmptyAnalytics message="No sentiment collected yet. Users can rate responses in chat." />
            ) : (
              <>
                <div className="sentiment-summary">
                  <strong>{analytics.rated.length}</strong><span>rated responses</span>
                </div>
                <div className="sentiment-list">
                  {sentiments.map(({ value, label, color }) => {
                    const count = analytics.rated.filter((message) => message.sentiment === value).length;
                    return (
                      <div className="sentiment-row" key={value}>
                        <span className="sentiment-label"><i style={{ backgroundColor: color }} />{label}</span>
                        <span className="sentiment-track"><i style={{ width: `${count / analytics.rated.length * 100}%`, backgroundColor: color }} /></span>
                        <b>{count}</b>
                      </div>
                    );
                  })}
                </div>
              </>
            )}
            <div className="sentiment-source-legend">
              <span><i className="source-human" /> Human provided <b>{analytics.human.length}</b></span>
              <span><i className="source-ai" /> AI evaluated <b>{analytics.ai.length}</b></span>
            </div>
          </section>

          <section className="dashboard-card usage-card">
            <div className="card-heading">
              <div><h2>Token usage</h2><p>Tracked from agent responses</p></div>
              <span className="card-heading-icon usage-icon"><ArrowDown size={17} /></span>
            </div>
            <div className="usage-breakdown">
              <div><span>Input tokens</span><strong>{formatTokens(analytics.inputTokens)}</strong></div>
              <div><span>Output tokens</span><strong>{formatTokens(analytics.outputTokens)}</strong></div>
              <div className="usage-total"><span>Total tracked</span><strong>{formatTokens(analytics.totalTokens)}</strong></div>
            </div>
            {analytics.stageRows.length > 0 && (
              <div className="stage-breakdown">
                <span className="stage-heading">Stage-wise breakdown</span>
                {analytics.stageRows.map(([stage, stats]) => (
                  <div className="stage-row" key={stage}>
                    <span>{stage}</span>
                    <b>{formatTokens(stats.tokens)} · ${stats.cost.toFixed(4)}</b>
                  </div>
                ))}
              </div>
            )}
            <p className="cost-disclaimer">Tracked per turn and per stage from Gemini API usage metadata.</p>
          </section>

          <section className="dashboard-card activity-card">
            <div className="card-heading">
              <div><h2>Recent conversations</h2><p>Latest activity in this browser</p></div>
              <span className="card-heading-icon activity-icon"><MessageCircle size={17} /></span>
            </div>
            {conversations.length === 0 ? (
              <EmptyAnalytics message="Your conversation activity will show here." />
            ) : (
              <div className="activity-list">
                {conversations.slice(0, 5).map((conversation) => (
                  <div className="activity-row" key={conversation.id}>
                    <span className="activity-avatar"><MessageCircle size={15} /></span>
                    <span className="activity-copy"><strong>{conversation.title}</strong><small>{conversation.messages.length - 1} messages</small></span>
                    <time>{formatListDate(conversation.updatedAt)}</time>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
        <footer className="analytics-footer"><span className="footer-dot" /> Persisted in the backend SQLite database with browser cache fallback.</footer>
      </section>
    </main>
  );
}

function MetricCard({
  icon,
  label,
  value,
  note,
  tint,
}: {
  icon: ReactNode;
  label: string;
  value: string;
  note: string;
  tint: string;
}) {
  return (
    <article className="metric-card">
      <span className={`metric-icon ${tint}`}>{icon}</span>
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{value}</strong>
      <span className="metric-note">{note}</span>
    </article>
  );
}

function EmptyAnalytics({ message }: { message: string }) {
  return <div className="empty-analytics"><span><BarChart3 size={17} /></span><p>{message}</p></div>;
}
