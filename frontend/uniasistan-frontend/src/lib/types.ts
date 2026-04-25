export type UserRole =
  | 'student'
  | 'academic_staff'
  | 'administrative_staff'
  | 'prospective_student';

export type MessageRole = 'user' | 'assistant';

export interface UserRead {
  id: number;
  email: string;
  full_name: string;
  role: UserRole;
  is_active: boolean;
  created_at: string;
}

export interface ConversationRead {
  id: number;
  user_id: number;
  title: string;
  is_pinned: boolean;
  pinned_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface MessageRead {
  id: number;
  conversation_id: number;
  role: MessageRole;
  content: string;
  sources: Record<string, unknown> | null;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
}

export interface UnitGroup {
  type: string;
  units: string[];
}
