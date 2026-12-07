import React, { useState } from "react";
import { Modal, Pressable, Text, View } from "react-native";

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
import {
  AuditTab,
  ContactsTab,
  ExpensesTab,
  LogsTab,
  RemindersTab,
  StudioTab,
  TodosTab,
} from "./OrganizerTabs";
import type { HudModuleKey } from "./VoiceTab";

const MODULE_TITLES: Record<HudModuleKey, string> = {
  tasks: "MODULE // TASKS & REMINDERS",
  expenses: "MODULE // EXPENSE TRACKER",
  studio: "MODULE // CREATIVE STUDIO",
  contacts: "MODULE // CONTACTS",
  logs: "MODULE // TELEMETRY LOGS",
  audit: "MODULE // AUDIT TRAIL",
};

export function HudDrawer(
  props: Readonly<{
    activeModule: HudModuleKey | null;
    busy: boolean;
    todos: TodoItem[];
    newTodo: string;
    reminders: ReminderItem[];
    expenses: ExpenseItem[];
    expenseAmount: string;
    expenseDesc: string;
    creations: CreationItem[];
    studioFilter: "all" | "story" | "song" | "idea";
    contacts: ContactItem[];
    contactName: string;
    contactPhone: string;
    appLogs: LogEntry[];
    serverLogs: LogEntry[];
    logSource: "app" | "server";
    loadingLogs: boolean;
    auditItems: AuditLogItem[];
    auditSummary: AuditSummary;
    auditCategory: AuditCategory;
    loadingAudit: boolean;
    onClose: () => void;
    onChangeNewTodo: (val: string) => void;
    onAddTodo: () => void;
    onToggleTodo: (item: TodoItem) => void;
    onDeleteTodo: (id: number) => void;
    onToggleReminder: (item: ReminderItem) => void;
    onDeleteReminder: (id: number) => void;
    onChangeExpenseAmount: (val: string) => void;
    onChangeExpenseDesc: (val: string) => void;
    onAddExpense: () => void;
    onDeleteExpense: (id: number) => void;
    onChangeStudioFilter: (next: "all" | "story" | "song" | "idea") => void;
    onDeleteCreation: (id: number) => void;
    onChangeContactName: (val: string) => void;
    onChangeContactPhone: (val: string) => void;
    onSaveContact: () => void;
    onDeleteContact: (id: number) => void;
    onChangeLogSource: (src: "app" | "server") => void;
    onRefreshServerLogs: () => void;
    onClearAppLogs: () => void;
    onChangeAuditCategory: (category: AuditCategory) => void;
    onRefreshAudit: () => void;
  }>
) {
  const [tasksSubTab, setTasksSubTab] = useState<"todos" | "reminders">("todos");

  if (!props.activeModule) return null;

  function renderContent() {
    if (props.activeModule === "tasks") {
      return (
        <View style={styles.tabBody}>
          <View style={styles.subTabRow}>
            {(["todos", "reminders"] as const).map((sub) => (
              <Pressable
                key={sub}
                style={[styles.subTabBtn, tasksSubTab === sub && styles.subTabBtnActive]}
                onPress={() => setTasksSubTab(sub)}
              >
                <Text
                  style={[styles.subTabText, tasksSubTab === sub && styles.subTabTextActive]}
                >
                  {sub === "todos" ? "TO-DOS" : "REMINDERS"}
                </Text>
              </Pressable>
            ))}
          </View>
          {tasksSubTab === "todos" ? (
            <TodosTab
              todos={props.todos}
              newTodo={props.newTodo}
              busy={props.busy}
              onChangeNewTodo={props.onChangeNewTodo}
              onAdd={props.onAddTodo}
              onToggle={props.onToggleTodo}
              onDelete={props.onDeleteTodo}
            />
          ) : (
            <RemindersTab
              reminders={props.reminders}
              busy={props.busy}
              onToggle={props.onToggleReminder}
              onDelete={props.onDeleteReminder}
            />
          )}
        </View>
      );
    }
    if (props.activeModule === "expenses") {
      return (
        <ExpensesTab
          expenses={props.expenses}
          amount={props.expenseAmount}
          description={props.expenseDesc}
          busy={props.busy}
          onChangeAmount={props.onChangeExpenseAmount}
          onChangeDescription={props.onChangeExpenseDesc}
          onAdd={props.onAddExpense}
          onDelete={props.onDeleteExpense}
        />
      );
    }
    if (props.activeModule === "studio") {
      return (
        <StudioTab
          creations={props.creations}
          filter={props.studioFilter}
          busy={props.busy}
          onChangeFilter={props.onChangeStudioFilter}
          onDelete={props.onDeleteCreation}
        />
      );
    }
    if (props.activeModule === "contacts") {
      return (
        <ContactsTab
          contacts={props.contacts}
          contactName={props.contactName}
          contactPhone={props.contactPhone}
          busy={props.busy}
          onChangeName={props.onChangeContactName}
          onChangePhone={props.onChangeContactPhone}
          onSave={props.onSaveContact}
          onDelete={props.onDeleteContact}
        />
      );
    }
    if (props.activeModule === "audit") {
      return (
        <AuditTab
          items={props.auditItems}
          summary={props.auditSummary}
          category={props.auditCategory}
          loading={props.loadingAudit}
          onChangeCategory={props.onChangeAuditCategory}
          onRefresh={props.onRefreshAudit}
        />
      );
    }
    return (
      <LogsTab
        source={props.logSource}
        appLogs={props.appLogs}
        serverLogs={props.serverLogs}
        loading={props.loadingLogs}
        onChangeSource={props.onChangeLogSource}
        onRefreshServer={props.onRefreshServerLogs}
        onClearAppLogs={props.onClearAppLogs}
      />
    );
  }

  return (
    <Modal visible animationType="slide" transparent onRequestClose={props.onClose}>
      <View style={styles.drawerBackdrop}>
        <View style={styles.drawerPanel}>
          <View style={styles.drawerHeader}>
            <Text style={styles.drawerTitle}>{MODULE_TITLES[props.activeModule]}</Text>
            <Pressable style={styles.drawerCloseBtn} onPress={props.onClose}>
              <Text style={styles.drawerCloseText}>CLOSE [X]</Text>
            </Pressable>
          </View>
          {renderContent()}
        </View>
      </View>
    </Modal>
  );
}
