import { createClient, type SupabaseClient } from '@supabase/supabase-js';

export interface IdentificationRecord {
    id?: number;
    dataset_name: string;
    scientific_name: string;
    morphological_group: string;
    confidence: number;
    language: string;
    crop: string;
    created_at?: string;
}

export interface ContactSubmissionRecord {
    name: string;
    email: string;
    subject: string;
    message: string;
    language: string;
    created_at?: string;
}

function normalizeSupabaseUrl(rawUrl: string | undefined): string {
    if (!rawUrl) return '';
    return rawUrl.trim().replace(/\/rest\/v1\/?$/i, '').replace(/\/+$/, '');
}

let cachedClient: SupabaseClient | null = null;
let initialized = false;

export function getSupabaseClient(): SupabaseClient | null {
    if (initialized) return cachedClient;
    initialized = true;

    const url = normalizeSupabaseUrl(process.env.SUPABASE_URL);
    const key = (process.env.SUPABASE_SERVICE_ROLE_KEY || '').trim();

    if (!url || !key) {
        return null;
    }

    cachedClient = createClient(url, key, {
        auth: {
            persistSession: false,
            autoRefreshToken: false,
        },
    });
    return cachedClient;
}

const memoryIdentifications: IdentificationRecord[] = [];
const memoryContacts: ContactSubmissionRecord[] = [];

export async function saveIdentification(record: IdentificationRecord): Promise<void> {
    const entry: IdentificationRecord = {
        ...record,
        created_at: record.created_at || new Date().toISOString(),
    };
    memoryIdentifications.unshift(entry);
    if (memoryIdentifications.length > 50) {
        memoryIdentifications.length = 50;
    }

    const supabase = getSupabaseClient();
    if (!supabase) return;

    try {
        const { error } = await supabase.from('weed_identifications').insert({
            dataset_name: entry.dataset_name,
            scientific_name: entry.scientific_name,
            morphological_group: entry.morphological_group,
            confidence: entry.confidence,
            language: entry.language,
            crop: entry.crop,
        });
        if (error) {
            console.error('Failed to persist identification to Supabase:', error.message);
        }
    } catch (err) {
        console.error('Supabase identification insert error:', err);
    }
}

export async function getRecentIdentifications(limit = 6): Promise<IdentificationRecord[]> {
    const supabase = getSupabaseClient();
    if (supabase) {
        try {
            const { data, error } = await supabase
                .from('weed_identifications')
                .select('id, dataset_name, scientific_name, morphological_group, confidence, language, crop, created_at')
                .order('created_at', { ascending: false })
                .limit(limit);
            if (!error && Array.isArray(data)) {
                return data as IdentificationRecord[];
            }
            if (error) {
                console.error('Failed to fetch recent identifications from Supabase:', error.message);
            }
        } catch (err) {
            console.error('Supabase identification query error:', err);
        }
    }
    return memoryIdentifications.slice(0, limit);
}

export async function saveContactMessage(record: ContactSubmissionRecord): Promise<void> {
    const entry: ContactSubmissionRecord = {
        ...record,
        created_at: record.created_at || new Date().toISOString(),
    };
    memoryContacts.push(entry);

    const supabase = getSupabaseClient();
    if (!supabase) return;

    try {
        const { error } = await supabase.from('contact_messages').insert({
            name: entry.name,
            email: entry.email,
            subject: entry.subject,
            message: entry.message,
            language: entry.language,
        });
        if (error) {
            console.error('Failed to persist contact message to Supabase:', error.message);
        }
    } catch (err) {
        console.error('Supabase contact insert error:', err);
    }
}
