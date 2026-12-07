import React from "react";
import { FlatList, Pressable, Share, Text, TextInput, View } from "react-native";

import { styles } from "../styles";
import type {
  AuditCategory,
  AuditLogItem,
  AuditSummary,
  ContactItem,
  CreationItem,
  ExpenseItem,
  LogEntry,
  ReminderItem,
  TodoItem,
} from "../types";

function DeleteRowCard(
  props: Readonly<{
    children: React.ReactNode;
    busy?: boolean;
    onDelete: () => void;
  }>
) {
  return (
    <View style={styles.rowCard}>
      {props.children}
      <Pressable onPress={props.onDelete} disabled={props.busy}>
        <Text style={styles.deleteText}>{props.busy ? "..." : "Delete"}</Text>
      </Pressable>
    </View>
  );
}

export function TodosTab(
  props: Readonly<{
    todos: TodoItem[];
    newTodo: string;
    busy: boolean;
    onChangeNewTodo: (val: string) => void;
    onAdd: () => void;
    onToggle: (item: TodoItem) => void;
    onDelete: (id: number) => void;
  }>
) {
  return (
    <View style={styles.tabBody}>
      <View style={styles.inlineRow}>
        <TextInput
          style={[styles.input, { flex: 1, marginBottom: 0 }]}
          value={props.newTodo}
          onChangeText={props.onChangeNewTodo}
          placeholder="New task..."
          placeholderTextColor="#666"
          editable={!props.busy}
        />
        <Pressable
          style={[styles.addBtn, props.busy && styles.micBusy]}
          onPress={props.onAdd}
          disabled={props.busy}
        >
          <Text style={styles.modalBtnText}>{props.busy ? "Saving..." : "Add"}</Text>
        </Pressable>
      </View>
      <FlatList
        data={props.todos}
        keyExtractor={(item) => String(item.id)}
        contentContainerStyle={styles.listContent}
        renderItem={({ item }) => (
          <DeleteRowCard busy={props.busy} onDelete={() => props.onDelete(item.id)}>
            <Pressable style={{ flex: 1 }} onPress={() => props.onToggle(item)} disabled={props.busy}>
              <Text style={[styles.rowTitle, item.done && styles.doneText]}>
                {item.done ? "[x] " : "[ ] "}
                {item.title}
              </Text>
            </Pressable>
          </DeleteRowCard>
        )}
      />
    </View>
  );
}

export function RemindersTab(
  props: Readonly<{
    reminders: ReminderItem[];
    busy: boolean;
    onToggle: (item: ReminderItem) => void;
    onDelete: (id: number) => void;
  }>
) {
  return (
    <FlatList
      data={props.reminders}
      keyExtractor={(item) => String(item.id)}
      contentContainerStyle={styles.listContent}
      ListEmptyComponent={
        <Text style={styles.emptyText}>No reminders yet. Say &quot;Remind me at 8 PM to...&quot;</Text>
      }
      renderItem={({ item }) => (
        <DeleteRowCard busy={props.busy} onDelete={() => props.onDelete(item.id)}>
          <Pressable style={{ flex: 1 }} onPress={() => props.onToggle(item)} disabled={props.busy}>
            <Text style={[styles.rowTitle, item.done && styles.doneText]}>
              {item.done ? "[x] " : "[ ] "}
              {item.title}
            </Text>
            <Text style={styles.timestamp}>{new Date(item.due_at).toLocaleString()}</Text>
          </Pressable>
        </DeleteRowCard>
      )}
    />
  );
}

export function ExpensesTab(
  props: Readonly<{
    expenses: ExpenseItem[];
    amount: string;
    description: string;
    busy: boolean;
    onChangeAmount: (val: string) => void;
    onChangeDescription: (val: string) => void;
    onAdd: () => void;
    onDelete: (id: number) => void;
  }>
) {
  return (
    <View style={styles.tabBody}>
      <View style={styles.inlineRow}>
        <TextInput
          style={[styles.input, { width: 90, marginBottom: 0 }]}
          value={props.amount}
          onChangeText={props.onChangeAmount}
          placeholder="Amount"
          placeholderTextColor="#666"
          keyboardType="numeric"
          editable={!props.busy}
        />
        <TextInput
          style={[styles.input, { flex: 1, marginBottom: 0 }]}
          value={props.description}
          onChangeText={props.onChangeDescription}
          placeholder="Item (e.g. Lunch)"
          placeholderTextColor="#666"
          editable={!props.busy}
        />
        <Pressable
          style={[styles.addBtn, props.busy && styles.micBusy]}
          onPress={props.onAdd}
          disabled={props.busy}
        >
          <Text style={styles.modalBtnText}>{props.busy ? "Saving..." : "Add"}</Text>
        </Pressable>
      </View>
      <FlatList
        data={props.expenses}
        keyExtractor={(item) => String(item.id)}
        contentContainerStyle={styles.listContent}
        ListEmptyComponent={
          <Text style={styles.emptyText}>No expenses yet. Say &quot;Spent 200 on lunch&quot;.</Text>
        }
        renderItem={({ item }) => (
          <DeleteRowCard busy={props.busy} onDelete={() => props.onDelete(item.id)}>
            <View style={{ flex: 1 }}>
              <Text style={styles.rowTitle}>
                {item.amount} — {item.description}
              </Text>
              <Text style={styles.timestamp}>{item.category}</Text>
            </View>
          </DeleteRowCard>
        )}
      />
    </View>
  );
}

export function StudioTab(
  props: Readonly<{
    creations: CreationItem[];
    filter: "all" | "story" | "song" | "idea";
    busy: boolean;
    onChangeFilter: (next: "all" | "story" | "song" | "idea") => void;
    onDelete: (id: number) => void;
  }>
) {
  const visible =
    props.filter === "all"
      ? props.creations
      : props.creations.filter((item) => item.kind === props.filter);

  return (
    <View style={styles.tabBody}>
      <View style={styles.inlineRow}>
        {(["all", "story", "song", "idea"] as const).map((kind) => (
          <Pressable
            key={kind}
            style={[styles.settingsBtn, props.filter === kind && styles.settingsBtnActive]}
            onPress={() => props.onChangeFilter(kind)}
          >
            <Text style={styles.settingsBtnText}>{kind.toUpperCase()}</Text>
          </Pressable>
        ))}
      </View>
      <FlatList
        data={visible}
        keyExtractor={(item) => String(item.id)}
        contentContainerStyle={styles.listContent}
        ListEmptyComponent={
          <Text style={styles.emptyText}>
            No saved stories, songs, or ideas yet. Try &quot;Write a story about space&quot;,
            &quot;Sing a song about rain&quot;, or &quot;Create an idea for a fitness app&quot;.
          </Text>
        }
        renderItem={({ item }) => (
          <View style={styles.card}>
            <View style={styles.cardTop}>
              <Text style={styles.badge}>{item.kind}</Text>
              <Pressable onPress={() => props.onDelete(item.id)} disabled={props.busy}>
                <Text style={styles.deleteText}>{props.busy ? "..." : "Delete"}</Text>
              </Pressable>
            </View>
            <Text style={styles.rowTitle}>{item.title}</Text>
            <Text style={[styles.replyText, { marginTop: 6 }]}>{item.content}</Text>
          </View>
        )}
      />
    </View>
  );
}

export function ContactsTab(
  props: Readonly<{
    contacts: ContactItem[];
    contactName: string;
    contactPhone: string;
    busy: boolean;
    onChangeName: (val: string) => void;
    onChangePhone: (val: string) => void;
    onSave: () => void;
    onDelete: (id: number) => void;
  }>
) {
  return (
    <View style={styles.tabBody}>
      <View style={styles.stackedForm}>
        <TextInput
          style={[styles.input, { marginBottom: 0 }]}
          value={props.contactName}
          onChangeText={props.onChangeName}
          placeholder="Name (e.g. Mom)"
          placeholderTextColor="#666"
          editable={!props.busy}
        />
        <View style={styles.composerRow}>
          <TextInput
            style={[styles.input, { flex: 1, marginBottom: 0 }]}
            value={props.contactPhone}
            onChangeText={props.onChangePhone}
            placeholder="Phone number"
            placeholderTextColor="#666"
            keyboardType="phone-pad"
            editable={!props.busy}
          />
          <Pressable
            style={[styles.addBtn, props.busy && styles.micBusy]}
            onPress={props.onSave}
            disabled={props.busy}
          >
            <Text style={styles.modalBtnText}>{props.busy ? "Saving..." : "Save"}</Text>
          </Pressable>
        </View>
      </View>
      <FlatList
        data={props.contacts}
        keyExtractor={(item) => String(item.id)}
        contentContainerStyle={styles.listContent}
        renderItem={({ item }) => (
          <DeleteRowCard busy={props.busy} onDelete={() => props.onDelete(item.id)}>
            <View style={{ flex: 1 }}>
              <Text style={styles.rowTitle}>{item.name}</Text>
              <Text style={styles.timestamp}>{item.phone}</Text>
            </View>
          </DeleteRowCard>
        )}
      />
    </View>
  );
}

function getLogLevelStyle(level: string) {
  if (level === "error") return styles.logLevelError;
  if (level === "warn" || level === "warning") return styles.logLevelWarn;
  return styles.logLevelInfo;
}

export function LogsTab(
  props: Readonly<{
    source: "app" | "server";
    appLogs: LogEntry[];
    serverLogs: LogEntry[];
    loading: boolean;
    onChangeSource: (source: "app" | "server") => void;
    onRefreshServer: () => void;
    onClearAppLogs: () => void;
  }>
) {
  const entries = props.source === "app" ? props.appLogs : props.serverLogs;

  function handleExportLogs() {
    if (entries.length === 0) return;
    const text = entries
      .map((item) => `[${item.time}] [${item.level.toUpperCase()}] ${item.event}: ${item.detail}`)
      .join("\n");
    void Share.share({ message: text });
  }

  return (
    <View style={styles.tabBody}>
      <View style={styles.inlineRow}>
        {(["app", "server"] as const).map((src) => {
          const active = props.source === src;
          return (
            <Pressable
              key={src}
              style={[styles.settingsBtn, active && styles.settingsBtnActive]}
              onPress={() => props.onChangeSource(src)}
            >
              <Text style={styles.settingsBtnText}>
                {src === "app" ? "App Logs" : "Server Logs"}
              </Text>
            </Pressable>
          );
        })}
        <View style={{ flex: 1 }} />
        <Pressable
          style={[styles.settingsBtn, entries.length === 0 && styles.micBusy]}
          onPress={handleExportLogs}
          disabled={entries.length === 0}
        >
          <Text style={styles.settingsBtnText}>Share</Text>
        </Pressable>
        {props.source === "server" ? (
          <Pressable
            style={[styles.settingsBtn, props.loading && styles.micBusy]}
            onPress={props.onRefreshServer}
            disabled={props.loading}
          >
            <Text style={styles.settingsBtnText}>{props.loading ? "Loading..." : "Refresh"}</Text>
          </Pressable>
        ) : (
          <Pressable style={styles.settingsBtn} onPress={props.onClearAppLogs}>
            <Text style={styles.settingsBtnText}>Clear</Text>
          </Pressable>
        )}
      </View>

      <FlatList
        data={entries}
        keyExtractor={(item, idx) => item.id ?? `${item.time}-${item.event}-${idx}`}
        contentContainerStyle={styles.listContent}
        ListEmptyComponent={
          <Text style={styles.emptyText}>
            {props.source === "app"
              ? "No app logs yet. Voice turns, health checks, and errors appear here."
              : "No server logs fetched. Tap Refresh to load recent logs from /api/v1/logs."}
          </Text>
        }
        renderItem={({ item }) => (
          <View style={styles.logCard}>
            <View style={styles.logHeader}>
              <Text style={[styles.logLevelBadge, getLogLevelStyle(item.level)]}>
                {item.level.toUpperCase()}
              </Text>
              <Text style={styles.logEvent} numberOfLines={1}>
                {item.event}
              </Text>
              <Text style={styles.logTime}>{item.time}</Text>
            </View>
            {item.detail ? <Text style={styles.logDetail}>{item.detail}</Text> : null}
          </View>
        )}
      />
    </View>
  );
}

const AUDIT_CATEGORIES: readonly AuditCategory[] = [
  "all",
  "turn",
  "action",
  "organizer",
  "settings",
  "auth",
];

export function AuditTab(
  props: Readonly<{
    items: AuditLogItem[];
    summary: AuditSummary;
    category: AuditCategory;
    loading: boolean;
    onChangeCategory: (category: AuditCategory) => void;
    onRefresh: () => void;
  }>
) {
  function handleExportAudit() {
    if (props.items.length === 0) return;
    const text = props.items
      .map(
        (item) =>
          `[${item.created_at}] [${item.status.toUpperCase()}] [${item.category}] ${item.event}: ${item.detail}`
      )
      .join("\n");
    void Share.share({ message: text });
  }

  return (
    <View style={styles.tabBody}>
      <View style={styles.inlineRow}>
        <Text style={[styles.sectionTitle, { flexShrink: 1 }]}>
          TOTAL: {props.summary.total} · OK: {props.summary.ok} · WARN: {props.summary.warn} · ERR:{" "}
          {props.summary.error}
        </Text>
        <View style={{ flex: 1 }} />
        <Pressable
          style={[styles.settingsBtn, props.items.length === 0 && styles.micBusy]}
          onPress={handleExportAudit}
          disabled={props.items.length === 0}
        >
          <Text style={styles.settingsBtnText}>Share</Text>
        </Pressable>
        <Pressable
          style={[styles.settingsBtn, props.loading && styles.micBusy]}
          onPress={props.onRefresh}
          disabled={props.loading}
        >
          <Text style={styles.settingsBtnText}>{props.loading ? "Loading..." : "Refresh"}</Text>
        </Pressable>
      </View>

      <View style={[styles.subTabRow, { flexWrap: "wrap" }]}>
        {AUDIT_CATEGORIES.map((cat) => (
          <Pressable
            key={cat}
            style={[
              styles.subTabBtn,
              { minWidth: "30%" },
              props.category === cat && styles.subTabBtnActive,
            ]}
            onPress={() => props.onChangeCategory(cat)}
          >
            <Text
              style={[styles.subTabText, props.category === cat && styles.subTabTextActive]}
              numberOfLines={1}
            >
              {cat.toUpperCase()}
            </Text>
          </Pressable>
        ))}
      </View>

      <FlatList
        data={props.items}
        keyExtractor={(item) => String(item.id)}
        contentContainerStyle={styles.listContent}
        ListEmptyComponent={
          <Text style={styles.emptyText}>
            No audit entries yet. Turns, actions, organizer edits, and settings changes appear here.
          </Text>
        }
        renderItem={({ item }) => (
          <View style={styles.logCard}>
            <View style={styles.logHeader}>
              <Text style={[styles.logLevelBadge, getLogLevelStyle(item.status)]}>
                {item.status.toUpperCase()}
              </Text>
              <Text style={styles.logEvent} numberOfLines={1}>
                [{item.category.toUpperCase()}] {item.event}
              </Text>
              <Text style={styles.logTime}>{item.created_at}</Text>
            </View>
            {item.detail ? <Text style={styles.logDetail}>{item.detail}</Text> : null}
          </View>
        )}
      />
    </View>
  );
}
