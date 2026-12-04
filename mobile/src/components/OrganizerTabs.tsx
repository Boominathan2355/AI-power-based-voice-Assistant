import React from "react";
import { FlatList, Pressable, Text, TextInput, View } from "react-native";

import { styles } from "../styles";
import type { ContactItem, CreationItem, ExpenseItem, ReminderItem, TodoItem } from "../types";

function DeleteRowCard(
  props: Readonly<{
    children: React.ReactNode;
    onDelete: () => void;
  }>
) {
  return (
    <View style={styles.rowCard}>
      {props.children}
      <Pressable onPress={props.onDelete}>
        <Text style={styles.deleteText}>Delete</Text>
      </Pressable>
    </View>
  );
}

export function TodosTab(
  props: Readonly<{
    todos: TodoItem[];
    newTodo: string;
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
        />
        <Pressable style={styles.addBtn} onPress={props.onAdd}>
          <Text style={styles.modalBtnText}>Add</Text>
        </Pressable>
      </View>
      <FlatList
        data={props.todos}
        keyExtractor={(item) => String(item.id)}
        contentContainerStyle={styles.listContent}
        renderItem={({ item }) => (
          <DeleteRowCard onDelete={() => props.onDelete(item.id)}>
            <Pressable style={{ flex: 1 }} onPress={() => props.onToggle(item)}>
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
        <DeleteRowCard onDelete={() => props.onDelete(item.id)}>
          <Pressable style={{ flex: 1 }} onPress={() => props.onToggle(item)}>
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
        />
        <TextInput
          style={[styles.input, { flex: 1, marginBottom: 0 }]}
          value={props.description}
          onChangeText={props.onChangeDescription}
          placeholder="Item (e.g. Lunch)"
          placeholderTextColor="#666"
        />
        <Pressable style={styles.addBtn} onPress={props.onAdd}>
          <Text style={styles.modalBtnText}>Add</Text>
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
          <DeleteRowCard onDelete={() => props.onDelete(item.id)}>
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
              <Pressable onPress={() => props.onDelete(item.id)}>
                <Text style={styles.deleteText}>Delete</Text>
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
        />
        <View style={styles.composerRow}>
          <TextInput
            style={[styles.input, { flex: 1, marginBottom: 0 }]}
            value={props.contactPhone}
            onChangeText={props.onChangePhone}
            placeholder="Phone number"
            placeholderTextColor="#666"
            keyboardType="phone-pad"
          />
          <Pressable style={styles.addBtn} onPress={props.onSave}>
            <Text style={styles.modalBtnText}>Save</Text>
          </Pressable>
        </View>
      </View>
      <FlatList
        data={props.contacts}
        keyExtractor={(item) => String(item.id)}
        contentContainerStyle={styles.listContent}
        renderItem={({ item }) => (
          <DeleteRowCard onDelete={() => props.onDelete(item.id)}>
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
